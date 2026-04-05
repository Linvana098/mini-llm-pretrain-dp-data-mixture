"""
Mixture 评估模块
================
比较 3 组 Mixture 训练出的模型在多个维度上的表现差异。

评估维度：
1. 混合验证集 PPL（整体能力）
2. 中文子集 PPL（中文能力）
3. 英文子集 PPL（英文能力）
4. 收敛速度（达到目标 loss 的步数）
5. 训练稳定性（loss spike 次数、grad norm 方差）
"""

import os
import json
import math
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List
from torch.amp import autocast

from src.utils import setup_logging, get_device


class MixtureEvaluator:
    """Data Mixture 评估器。"""

    def __init__(self):
        self.logger = setup_logging()
        self.device = get_device()

    def compute_ppl_on_loader(
        self,
        model: nn.Module,
        dataloader,
        use_bf16: bool = True,
        max_batches: int = 100
    ) -> Dict[str, float]:
        """在指定 DataLoader 上计算 PPL。"""
        model.eval()
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= max_batches:
                    break
                batch = batch.to(self.device)
                with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss = model(input_ids=batch, targets=batch)
                if loss is not None:
                    n_tokens = batch.shape[0] * (batch.shape[1] - 1)
                    total_loss += loss.item() * n_tokens
                    total_tokens += n_tokens

        avg_loss = total_loss / max(total_tokens, 1)
        ppl = math.exp(min(avg_loss, 20))
        return {"loss": avg_loss, "ppl": ppl, "tokens_evaluated": total_tokens}

    def analyze_training_stability(self, loss_history: List[float]) -> Dict:
        """
        分析训练稳定性。

        计算：
        - loss spike 次数（超过滑动平均 3 倍）
        - loss 方差
        - grad norm 方差（如果有记录）
        - 收敛趋势（前半段 vs 后半段的 loss 下降量）
        """
        if not loss_history:
            return {}

        arr = np.array(loss_history)
        window = 50

        # 计算 spike 次数
        spike_count = 0
        for i in range(window, len(arr)):
            recent_mean = np.mean(arr[max(0, i-window):i])
            if arr[i] > recent_mean * 3.0:
                spike_count += 1

        # 收敛速度：找到 loss 首次低于初始 loss 50% 的步数
        initial_loss = np.mean(arr[:10])
        target_loss = initial_loss * 0.5
        convergence_step = None
        for i, l in enumerate(arr):
            if l < target_loss:
                convergence_step = i
                break

        return {
            "spike_count": spike_count,
            "loss_std": float(np.std(arr[-100:])),  # 最后 100 步的标准差
            "initial_loss": float(initial_loss),
            "final_loss": float(np.mean(arr[-10:])),
            "loss_drop": float(initial_loss - np.mean(arr[-10:])),
            "convergence_step": convergence_step,
        }

    def generate_comparison_report(
        self,
        results: Dict[str, Dict],
        output_dir: str = "reports"
    ) -> str:
        """
        生成 Mixture 对比报告。

        Args:
            results: {"mix_a": {...}, "mix_b": {...}, "mix_c": {...}}

        Returns:
            报告文件路径
        """
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, "mixture_evaluation_report.md")

        lines = [
            "# Data Mixture 评估报告",
            "",
            "## 实验设置",
            f"- 模型: Baseline (51.3M 参数)",
            f"- 训练 token 数: ~200M / 组",
            f"- 唯一变量: Data Mixture 配比",
            "",
            "## 总体对比",
            "",
            "| Mixture | 中文比例 | 英文比例 | Val Loss | Val PPL | 收敛步数 | Spike 次数 |",
            "|---------|---------|---------|----------|---------|---------|-----------|",
        ]

        mix_ratios = {
            "mix_a": ("70%", "30%"),
            "mix_b": ("50%", "50%"),
            "mix_c": ("30%", "70%"),
        }

        for mix_name, r in results.items():
            zh, en = mix_ratios.get(mix_name, ("?", "?"))
            val_loss = r.get("best_val_loss", "N/A")
            val_ppl = r.get("best_val_ppl", "N/A")
            stability = r.get("stability", {})
            conv = stability.get("convergence_step", "N/A")
            spikes = stability.get("spike_count", "N/A")

            if isinstance(val_loss, float):
                val_loss = f"{val_loss:.4f}"
            if isinstance(val_ppl, float):
                val_ppl = f"{val_ppl:.1f}"

            lines.append(
                f"| {mix_name} | {zh} | {en} | {val_loss} | {val_ppl} | {conv} | {spikes} |"
            )

        lines += [
            "",
            "## 分析结论",
            "",
            "（请根据实际实验结果填写以下分析）",
            "",
            "### 1. 中英文比例对 PPL 的影响",
            "- Mix-A（中文主导）在中文验证集上 PPL 最低/最高？",
            "- Mix-C（英文主导）在英文验证集上 PPL 最低/最高？",
            "- 是否存在跨语言迁移效应？",
            "",
            "### 2. 收敛速度对比",
            "- 哪组 Mixture 收敛最快？可能原因是什么？",
            "",
            "### 3. 训练稳定性",
            "- 哪组 Mixture 的 loss spike 最少？",
            "- 数据多样性是否影响训练稳定性？",
            "",
            "### 4. 最优 Mixture 推荐",
            "- 综合以上指标，推荐用于主模型训练的 Mixture 是：",
            "- 推荐理由：",
        ]

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        # 保存原始数据
        data_path = os.path.join(output_dir, "mixture_results.json")
        with open(data_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        self.logger.info(f"评估报告: {report_path}")
        return report_path