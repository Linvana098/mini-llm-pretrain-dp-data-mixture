"""
DDP 真正多卡训练（nccl）
========================

启动: torchrun --nproc_per_node=2 --master_port=29500 scripts/06_simulate_ddp.py

双卡工作原理：
    Rank 0 → cuda:0    处理数据分片 0    ─┐
                                          ├─ all-reduce 梯度（nccl，GPU 直连）
    Rank 1 → cuda:1    处理数据分片 1    ─┘
                                          ↓
                                      相同的平均梯度
                                          ↓
                                      各自独立更新参数
                                      （参数始终一致）
"""
import os, sys, time, math, json
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.amp import autocast
from typing import Dict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.model import MiniLM, ModelConfig
from src.dataset import PretrainDataset
from src.lr_scheduler import get_cosine_schedule_with_warmup
from src.utils import count_parameters, format_number


class NullContext:
    def __enter__(self): return self
    def __exit__(self, *args): pass


def run_ddp_training(
    model_config_dict: dict,
    train_bin: str,
    train_idx: str,
    training_config: dict,
    output_path: str = "reports/ddp_results.json",
):
    """DDP 多卡训练。"""
    # ---- 从 torchrun 环境变量读取 ----
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # ★★★ 每个 rank 绑定独立 GPU ★★★
    # rank 0 → cuda:0, rank 1 → cuda:1
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # ★★★ nccl：GPU 间直接通信（NVLink / PCIe） ★★★
    dist.init_process_group(backend="nccl", init_method="env://")

    if rank == 0:
        print(f"  DDP 初始化: nccl, world_size={world_size}, "
              f"GPUs={torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"    cuda:{i} = {torch.cuda.get_device_name(i)}")

    # 模型
    torch.manual_seed(training_config.get("seed", 42))
    torch.cuda.manual_seed(training_config.get("seed", 42))
    model = MiniLM(ModelConfig.from_dict(model_config_dict)).to(device)

    if rank == 0:
        print(f"  模型: {format_number(count_parameters(model))} 参数")

    # ★★★ DDP: device_ids=[local_rank] 绑定到当前进程的 GPU ★★★
    ddp_model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        bucket_cap_mb=25,
        find_unused_parameters=False,
    )

    # 数据
    dataset = PretrainDataset(train_bin, train_idx)
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank,
        shuffle=True, seed=training_config.get("seed", 42),
    )
    batch_size = training_config.get("micro_batch_size", 4)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler,
        num_workers=2, pin_memory=True, drop_last=True,
    )

    # 优化器
    optimizer = torch.optim.AdamW(
        ddp_model.parameters(),
        lr=training_config.get("learning_rate", 3e-4),
        betas=(training_config.get("beta1", 0.9), training_config.get("beta2", 0.95)),
        weight_decay=training_config.get("weight_decay", 0.1),
    )

    # 训练
    max_steps = training_config.get("max_steps", 200)
    grad_accum = training_config.get("gradient_accumulation", 4)
    grad_clip = training_config.get("grad_clip", 1.0)

    ddp_model.train()
    data_iter = iter(dataloader)
    loss_history, step_times = [], []
    torch.cuda.reset_peak_memory_stats(device)

    if rank == 0:
        print(f"\n  DDP 训练开始 (world_size={world_size}, steps={max_steps})")
        print(f"  effective_batch = {batch_size} × {grad_accum} × {world_size} = "
              f"{batch_size * grad_accum * world_size} 序列/step")

    for step in range(max_steps):
        step_start = time.time()

        lr = get_cosine_schedule_with_warmup(
            step, training_config["learning_rate"],
            training_config.get("min_lr", 3e-5),
            training_config.get("warmup_steps", 30), max_steps,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                sampler.set_epoch(step)
                data_iter = iter(dataloader)
                batch = next(data_iter)

            batch = batch.to(device, non_blocking=True)

            # 梯度累积：中间步跳过 all-reduce
            ctx = ddp_model.no_sync() if micro < grad_accum - 1 else NullContext()
            with ctx:
                with autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = ddp_model(input_ids=batch, targets=batch)
                    loss = loss / grad_accum
                loss.backward()

            step_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), grad_clip)
        optimizer.step()

        loss_history.append(step_loss)
        step_times.append(time.time() - step_start)

        if rank == 0 and (step + 1) % 50 == 0:
            avg_t = sum(step_times[-50:]) / len(step_times[-50:])
            tok_s = batch_size * grad_accum * dataset.seq_len / avg_t
            # 多卡时总吞吐 = 单卡吞吐 × world_size
            total_tok_s = tok_s * world_size
            peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            print(f"    step={step+1:>4d}/{max_steps} | loss={step_loss:.4f} | "
                  f"lr={lr:.2e} | grad={grad_norm:.2f} | "
                  f"tok/s={total_tok_s:.0f}(total) | mem={peak:.0f}MB")

    # 收集结果
    peak_mem = torch.cuda.max_memory_allocated(device) / 1024 / 1024
    avg_step = sum(step_times) / max(len(step_times), 1)

    # 各 rank 汇报 final loss（验证参数一致性）
    loss_tensor = torch.tensor([loss_history[-1]], device=device)
    all_losses = [torch.zeros(1, device=device) for _ in range(world_size)]
    dist.all_gather(all_losses, loss_tensor)

    if rank == 0:
        alignment = [round(t.item(), 6) for t in all_losses]
        diff = max(alignment) - min(alignment)
        per_gpu_tok = batch_size * grad_accum * dataset.seq_len / avg_step
        total_tok = per_gpu_tok * world_size

        result = {
            "0": {
                "final_loss": loss_history[-1],
                "avg_step_time_ms": round(avg_step * 1000, 1),
                "peak_memory_mb": round(peak_mem, 1),
                "per_gpu_tokens_per_sec": round(per_gpu_tok, 0),
                "total_tokens_per_sec": round(total_tok, 0),
                "total_steps": len(loss_history),
                "loss_history": loss_history,
            },
            "world_size": world_size,
            "backend": "nccl",
            "loss_alignment": alignment,
        }

        print(f"\n  DDP 完成 | loss={loss_history[-1]:.4f} | mem={peak_mem:.0f}MB/GPU")
        print(f"  吞吐: {total_tok:.0f} tok/s (total), {per_gpu_tok:.0f} tok/s (per GPU)")
        print(f"  Loss 对齐: {alignment} (diff={diff:.6f}) {'✅' if diff < 0.01 else '⚠️'}")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2, default=str)

    dist.destroy_process_group()