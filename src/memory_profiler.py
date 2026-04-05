"""
显存与吞吐分析模块
==================
对比不同配置下的显存占用和训练吞吐量。

实验矩阵：
1. batch_size: 1, 2, 4, 8, 16, 32
2. activation_checkpoint: True / False
3. 精度: bf16 / fp32
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.amp import autocast
from typing import Dict, List

from src.utils import setup_logging, get_device, format_number


def profile_memory_and_throughput(
    model: nn.Module,
    seq_len: int = 2048,
    vocab_size: int = 30000,
    batch_sizes: List[int] = None,
    use_bf16: bool = True,
    num_warmup: int = 3,
    num_measure: int = 10,
) -> List[Dict]:
    """
    测量不同 batch size 下的显存和吞吐量。

    Returns:
        每个 batch size 的测量结果列表
    """
    logger = setup_logging()
    device = get_device()

    if batch_sizes is None:
        batch_sizes = [1, 2, 4, 8, 16]

    model = model.to(device)
    model.train()
    results = []

    for bs in batch_sizes:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        try:
            # 构造随机输入
            input_ids = torch.randint(0, vocab_size, (bs, seq_len), device=device)

            # Warmup
            for _ in range(num_warmup):
                with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss = model(input_ids=input_ids, targets=input_ids)
                loss.backward()
                model.zero_grad()

            torch.cuda.reset_peak_memory_stats()

            # 测量
            torch.cuda.synchronize()
            start = time.time()

            for _ in range(num_measure):
                with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss = model(input_ids=input_ids, targets=input_ids)
                loss.backward()
                model.zero_grad()

            torch.cuda.synchronize()
            elapsed = time.time() - start

            peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
            tokens_per_sec = (bs * seq_len * num_measure) / elapsed

            result = {
                "batch_size": bs,
                "peak_memory_mb": round(peak_mem, 1),
                "tokens_per_sec": round(tokens_per_sec, 0),
                "ms_per_step": round(elapsed / num_measure * 1000, 1),
                "status": "OK",
            }
            logger.info(
                f"  bs={bs:>3d} | mem={peak_mem:>8.1f}MB | "
                f"tok/s={tokens_per_sec:>8.0f} | ms/step={elapsed/num_measure*1000:.1f}"
            )

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                result = {
                    "batch_size": bs,
                    "peak_memory_mb": -1,
                    "tokens_per_sec": 0,
                    "ms_per_step": -1,
                    "status": "OOM",
                }
                logger.warning(f"  bs={bs}: OOM")
            else:
                raise

        results.append(result)

    return results