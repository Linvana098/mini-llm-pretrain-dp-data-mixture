"""
通用工具模块
============
配置加载、随机种子、日志初始化、设备选择等基础功能。
"""

import os
import sys
import yaml
import time
import random
import logging
import numpy as np
import torch
from typing import Dict, Any, Optional


def setup_logging(
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """配置全局日志。"""
    logger = logging.getLogger("mini_pretrain")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def load_config(config_path: str = "configs/train_config.yaml") -> Dict[str, Any]:
    """加载 YAML 配置文件。"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """
    设置全局随机种子，确保可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True   # 只使用确定性算法
        torch.backends.cudnn.benchmark = False  # 关闭 CuDNN 自动最优算法搜索


def get_device() -> torch.device:
    """自动选择可用设备。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(n: int) -> str:
    """将数字格式化为可读性更强的形式：42,000,000 → 42.0M"""
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    elif n >= 1e6:
        return f"{n / 1e6:.1f}M"
    elif n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def get_gpu_memory_mb() -> float:
    """获取当前 GPU 显存使用量（MB）。"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0.0


def get_gpu_peak_memory_mb() -> float:
    """获取 GPU 峰值显存使用量（MB）。"""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    return 0.0


def ensure_dirs(config: Dict) -> None:
    """创建所有输出目录。"""
    output = config.get("output", {})
    for key in ["checkpoint_dir", "log_dir", "report_dir"]:
        d = output.get(key, key)
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(output.get("report_dir", "reports"), "figures"), exist_ok=True)

    ckpt_dir = output.get("checkpoint_dir", "checkpoints")
    for sub in ["baseline_mix_a", "baseline_mix_b", "baseline_mix_c", "main_model"]:
        os.makedirs(os.path.join(ckpt_dir, sub), exist_ok=True)