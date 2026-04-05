"""步骤5：显存/吞吐对比实验"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.utils import load_config, setup_logging, ensure_dirs
from src.model import build_model
from src.memory_profiler import profile_memory_and_throughput
from torch.utils.checkpoint import checkpoint as activation_checkpoint

if __name__ == "__main__":
    logger = setup_logging(log_file="logs/05_memory_benchmark_02.log")
    config = load_config()
    ensure_dirs(config)

    if not torch.cuda.is_available():
        logger.error("此实验需要 GPU")
        sys.exit(1)

    report_lines = ["# 显存与吞吐对比报告\n"]

    for model_name, model_cfg in [("Baseline(51.3M)", config["baseline_model"]),
                                   ("Main(123.4M)", config["main_model"])]:
        logger.info(f"\n测试 {model_name}...")
        report_lines.append(f"\n## {model_name}\n")

        # bf16 测试
        model = build_model(model_cfg)
        logger.info("  bf16 模式:")
        report_lines.append("### bf16 开启 Activation Checkpointing\n")
        report_lines.append("| Batch Size | 峰值显存(MB) | Tokens/s | ms/step |")
        report_lines.append("|------------|-------------|----------|---------|")

        # 是否开启 Activation Checkpointing
        if config["main_training"].get("use_activation_checkpoint", False):
            """
            开启 Activation Checkpointing。

            原理：前向传播时不保存中间激活值（省显存），
            反向传播时重新计算需要的激活值（多一次前向计算，换显存）。

            显存节省：约 30%~50%，取决于模型深度。
            速度代价：约 20%~30%，因为多了一次前向计算。
            """
            for layer in model.layers:
                # 将每个 TransformerBlock 的 forward 包装为 checkpoint 版本
                layer._original_forward = layer.forward

                def make_ckpt_forward(module):
                    def ckpt_forward(x, cos_freq, sin_freq, mask=None):
                        return activation_checkpoint(
                            module._original_forward,
                            x, cos_freq, sin_freq, mask,
                            use_reentrant=False
                        )
                    return ckpt_forward

                layer.forward = make_ckpt_forward(layer)

            logger.info("已开启 Activation Checkpointing")

        results_bf16 = profile_memory_and_throughput(
            model, batch_sizes=[1, 2, 4, 8], use_bf16=True
        )
        for r in results_bf16:
            report_lines.append(
                f"| {r['batch_size']} | {r['peak_memory_mb']} | "
                f"{r['tokens_per_sec']} | {r['ms_per_step']} |"
            )

        del model
        torch.cuda.empty_cache()

        # fp32 测试
        model = build_model(model_cfg)
        logger.info("  fp32 模式:")
        report_lines.append("\n### fp32 开启 Activation Checkpointing\n")
        report_lines.append("| Batch Size | 峰值显存(MB) | Tokens/s | ms/step |")
        report_lines.append("|------------|-------------|----------|---------|")

        # 是否开启 Activation Checkpointing
        if config["main_training"].get("use_activation_checkpoint", False):
            for layer in model.layers:
                # 将每个 TransformerBlock 的 forward 包装为 checkpoint 版本
                layer._original_forward = layer.forward

                def make_ckpt_forward(module):
                    def ckpt_forward(x, cos_freq, sin_freq, mask=None):
                        return activation_checkpoint(
                            module._original_forward,
                            x, cos_freq, sin_freq, mask,
                            use_reentrant=False
                        )
                    return ckpt_forward

                layer.forward = make_ckpt_forward(layer)

            logger.info("已开启 Activation Checkpointing")

        results_fp32 = profile_memory_and_throughput(
            model, batch_sizes=[1, 2, 4], use_bf16=False
        )
        for r in results_fp32:
            report_lines.append(
                f"| {r['batch_size']} | {r['peak_memory_mb']} | "
                f"{r['tokens_per_sec']} | {r['ms_per_step']} |"
            )

        del model
        torch.cuda.empty_cache()

    report_path = "reports/memory_benchmark_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    logger.info(f"\n报告: {report_path}")