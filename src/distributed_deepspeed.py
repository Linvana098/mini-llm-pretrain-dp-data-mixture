"""
DeepSpeed ZeRO 真正多卡训练（nccl，原生 API）
==============================================

启动: torchrun --nproc_per_node=2 --master_port=29502 scripts/09_simulate_deepspeed.py --zero_stage 1

"""
import os, sys, time, json
import torch
import torch.distributed as dist
from typing import Dict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.model import MiniLM, ModelConfig
from src.dataset import PretrainDataset
from src.lr_scheduler import get_cosine_schedule_with_warmup
from src.utils import count_parameters, format_number

try:
    import deepspeed
    HAS_DEEPSPEED = True
except ImportError:
    HAS_DEEPSPEED = False


def print_memory_comparison(model_params: int, world_size: int = 2):
    """打印 ZeRO 各阶段显存对比。"""
    P = model_params
    param_b, grad_b, opt_b = P * 2, P * 2, P * 12
    N = world_size
    configs = {
        "DDP":    (param_b, grad_b, opt_b),
        "ZeRO-1": (param_b, grad_b, opt_b // N),
        "ZeRO-2": (param_b, grad_b // N, opt_b // N),
        "ZeRO-3": (param_b // N, grad_b // N, opt_b // N),
    }
    print(f"\n{'='*75}")
    print(f"  显存理论分析 ({format_number(P)} 参数, {N} GPUs, bf16+AdamW)")
    print(f"{'='*75}")
    print(f"  {'方案':<10} {'参数':<12} {'梯度':<12} {'优化器':<12} {'总计/GPU':<12}")
    print(f"  {'-'*58}")
    ddp_total = sum(configs["DDP"])
    for name, (p, g, o) in configs.items():
        total = p + g + o
        saving = f"(-{(1 - total / ddp_total) * 100:.0f}%)" if name != "DDP" else ""
        print(f"  {name:<10} {p/1e6:>8.1f}MB  {g/1e6:>8.1f}MB  "
              f"{o/1e6:>8.1f}MB  {total/1e6:>8.1f}MB  {saving}")


def run_deepspeed_training(
    model_config_dict: dict,
    train_bin: str, train_idx: str,
    training_config: dict,
    ds_config_path: str,
    zero_stage: int,
    output_path: str = "reports/deepspeed_results.json",
):
    """DeepSpeed ZeRO 多卡训练。"""
    if not HAS_DEEPSPEED:
        print("  ⚠️ DeepSpeed 未安装: pip install deepspeed")
        return

    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # ★★★ 每个 rank 绑定独立 GPU ★★★
    torch.cuda.set_device(local_rank)

    deepspeed.init_distributed(dist_backend="nccl")

    if rank == 0:
        print(f"  ZeRO-{zero_stage} | nccl, ws={world_size}, "
              f"GPUs={torch.cuda.device_count()}")

    # 模型（关掉 weight tying，避免共享权重的 view 问题）
    torch.manual_seed(training_config.get("seed", 42))
    model_cfg = dict(model_config_dict)
    model_cfg["weight_tying"] = False
    model = MiniLM(ModelConfig.from_dict(model_cfg))

    if rank == 0:
        print(f"  模型: {format_number(count_parameters(model))} 参数 (weight_tying=off)")

    # DeepSpeed 配置
    with open(ds_config_path, "r") as f:
        ds_config = json.load(f)

    micro_bs = training_config.get("micro_batch_size", 4)
    grad_accum = training_config.get("gradient_accumulation", 4)
    ds_config["train_micro_batch_size_per_gpu"] = micro_bs
    ds_config["gradient_accumulation_steps"] = grad_accum
    ds_config["train_batch_size"] = micro_bs * grad_accum * world_size

    ds_config.pop("optimizer", None)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.get("learning_rate", 3e-4),
        betas=(training_config.get("beta1", 0.9), training_config.get("beta2", 0.95)),
        eps=training_config.get("eps", 1e-8),
        weight_decay=training_config.get("weight_decay", 0.1),
    )

    # ★★★ DeepSpeed 初始化 engine ★★★
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer ,config=ds_config)

    if rank == 0:
        print(f"  Engine 就绪 | device={engine.device}")

    # 数据
    from torch.utils.data import DataLoader, DistributedSampler
    dataset = PretrainDataset(train_bin, train_idx)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=micro_bs, sampler=sampler,
                         num_workers=2, pin_memory=True, drop_last=True)

    # 训练
    max_steps = training_config.get("max_steps", 100)
    engine.train()
    data_iter = iter(loader)
    loss_history, step_times = [], []
    torch.cuda.reset_peak_memory_stats(local_rank)

    if rank == 0:
        print(f"\n  ZeRO-{zero_stage} 训练开始 (steps={max_steps})")

    for step in range(max_steps):
        step_start = time.time()
        lr = get_cosine_schedule_with_warmup(
            step, training_config["learning_rate"],
            training_config.get("min_lr", 3e-5),
            training_config.get("warmup_steps", 10), max_steps,
        )
        for pg in engine.optimizer.param_groups:
            pg["lr"] = lr

        try:
            batch = next(data_iter)
        except StopIteration:
            sampler.set_epoch(step)
            data_iter = iter(loader)
            batch = next(data_iter)

        batch = batch.to(engine.device)
        _, loss = engine(input_ids=batch, targets=batch)
        engine.backward(loss)
        engine.step()

        loss_history.append(loss.item())
        step_times.append(time.time() - step_start)

        if rank == 0 and (step + 1) % 25 == 0:
            avg_t = sum(step_times[-25:]) / len(step_times[-25:])
            tok_s = micro_bs * dataset.seq_len / avg_t * world_size
            peak = torch.cuda.max_memory_allocated(local_rank) / 1024 / 1024
            print(f"    step={step+1:>4d}/{max_steps} | loss={loss.item():.4f} | "
                  f"tok/s={tok_s:.0f}(total) | mem={peak:.0f}MB/GPU")

    peak_mem = torch.cuda.max_memory_allocated(local_rank) / 1024 / 1024
    avg_step = sum(step_times) / max(len(step_times), 1)
    per_gpu_tok = micro_bs * dataset.seq_len / avg_step

    if rank == 0:
        result = {f"zero{zero_stage}_rank0": {
            "zero_stage": zero_stage,
            "final_loss": loss_history[-1] if loss_history else None,
            "avg_step_time_ms": round(avg_step * 1000, 1),
            "peak_memory_mb": round(peak_mem, 1),
            "per_gpu_tokens_per_sec": round(per_gpu_tok, 0),
            "total_tokens_per_sec": round(per_gpu_tok * world_size, 0),
            "total_steps": len(loss_history),
            "loss_history": loss_history,
        }}
        print(f"\n  ZeRO-{zero_stage} 完成 | loss={loss_history[-1]:.4f} | mem={peak_mem:.0f}MB/GPU")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        existing = {}
        if os.path.exists(output_path):
            with open(output_path, "r") as f:
                existing = json.load(f)
        existing.update(result)
        with open(output_path, "w") as f:
            json.dump(existing, f, indent=2, default=str)

    dist.destroy_process_group()