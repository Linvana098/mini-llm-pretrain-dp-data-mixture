"""
FSDP 真正多卡训练（nccl）
=========================

启动: torchrun --nproc_per_node=2 --master_port=29501 scripts/07_simulate_fsdp.py --strategy FULL_SHARD
"""
import os, sys, time, json
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP, ShardingStrategy, MixedPrecision,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.model import MiniLM, ModelConfig, TransformerBlock
from src.dataset import PretrainDataset
from src.lr_scheduler import get_cosine_schedule_with_warmup
from src.utils import count_parameters, format_number


def run_fsdp_training(
    model_config_dict: dict,
    train_bin: str, train_idx: str,
    training_config: dict,
    sharding_strategy_name: str = "FULL_SHARD",
    output_path: str = "reports/fsdp_results.json",
):
    """FSDP 多卡训练。"""
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", init_method="env://")

    if rank == 0:
        print(f"  FSDP [{sharding_strategy_name}] nccl, ws={world_size}")

    torch.manual_seed(training_config.get("seed", 42))
    model = MiniLM(ModelConfig.from_dict(model_config_dict))

    strategy_map = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
    }
    sharding = strategy_map[sharding_strategy_name]

    from functools import partial

    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={TransformerBlock},
    )

    mixed_precision = MixedPrecision(
        param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16,
    )

    # ★★★ device_id=local_rank：每个 rank 的模型放到对应 GPU ★★★
    fsdp_model = FSDP(
        model, sharding_strategy=sharding, auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision, device_id=local_rank, use_orig_params=True,
    )

    if rank == 0:
        local_p = sum(p.numel() for p in fsdp_model.parameters())
        total_p = count_parameters(model)
        print(f"    总参数: {format_number(total_p)}, Rank 0 本地: {format_number(local_p)}, "
              f"分片比: {local_p / max(total_p, 1):.1%}")

    optimizer = torch.optim.AdamW(
        fsdp_model.parameters(),
        lr=training_config.get("learning_rate", 3e-4),
        betas=(training_config.get("beta1", 0.9), training_config.get("beta2", 0.95)),
        weight_decay=training_config.get("weight_decay", 0.1),
    )

    dataset = PretrainDataset(train_bin, train_idx)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    batch_size = training_config.get("micro_batch_size", 4)
    dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                             num_workers=2, pin_memory=True, drop_last=True)

    max_steps = training_config.get("max_steps", 200)
    grad_accum = training_config.get("gradient_accumulation", 4)
    grad_clip = training_config.get("grad_clip", 1.0)

    fsdp_model.train()
    data_iter = iter(dataloader)
    loss_history, step_times = [], []
    torch.cuda.reset_peak_memory_stats(device)

    if rank == 0:
        print(f"\n  训练开始 (steps={max_steps})")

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
            _, loss = fsdp_model(input_ids=batch, targets=batch)
            loss = loss / grad_accum
            loss.backward()
            step_loss += loss.item()

        fsdp_model.clip_grad_norm_(grad_clip)
        optimizer.step()
        loss_history.append(step_loss)
        step_times.append(time.time() - step_start)

        if rank == 0 and (step + 1) % 50 == 0:
            avg_t = sum(step_times[-50:]) / len(step_times[-50:])
            tok_s = batch_size * grad_accum * dataset.seq_len / avg_t * world_size
            peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            print(f"    step={step+1:>4d}/{max_steps} | loss={step_loss:.4f} | "
                  f"tok/s={tok_s:.0f}(total) | mem={peak:.0f}MB/GPU")

    peak_mem = torch.cuda.max_memory_allocated(device) / 1024 / 1024
    avg_step = sum(step_times) / max(len(step_times), 1)
    per_gpu_tok = batch_size * grad_accum * dataset.seq_len / avg_step

    if rank == 0:
        result = {f"{sharding_strategy_name}_rank0": {
            "strategy": sharding_strategy_name,
            "final_loss": loss_history[-1] if loss_history else None,
            "avg_step_time_ms": round(avg_step * 1000, 1),
            "peak_memory_mb": round(peak_mem, 1),
            "per_gpu_tokens_per_sec": round(per_gpu_tok, 0),
            "total_tokens_per_sec": round(per_gpu_tok * world_size, 0),
            "total_steps": len(loss_history),
            "loss_history": loss_history,
        }}
        print(f"\n  FSDP [{sharding_strategy_name}] 完成 | "
              f"loss={loss_history[-1]:.4f} | mem={peak_mem:.0f}MB/GPU")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        existing = {}
        if os.path.exists(output_path):
            with open(output_path, "r") as f:
                existing = json.load(f)
        existing.update(result)
        with open(output_path, "w") as f:
            json.dump(existing, f, indent=2, default=str)

    dist.destroy_process_group()