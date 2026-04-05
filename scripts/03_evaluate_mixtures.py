"""步骤3：Mixture 评估对比"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.utils import load_config, setup_logging, set_seed, ensure_dirs
from src.model import build_model
from src.dataset import load_mixture_data
from src.evaluator import MixtureEvaluator

if __name__ == "__main__":
    logger = setup_logging(log_file="logs/03_evaluate_mixtures.log")
    config = load_config()
    ensure_dirs(config)

    evaluator = MixtureEvaluator()
    results = {}

    # 加载 baseline 训练结果
    baseline_path = "reports/baseline_results.json"
    if os.path.exists(baseline_path):
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline_results = json.load(f)
    else:
        logger.error("请先运行 02_train_baseline.py")
        sys.exit(1)

    for mix_name in ["mix_a", "mix_b", "mix_c"]:
        logger.info(f"\n评估 {mix_name}...")

        # 加载最优模型
        ckpt_dir = os.path.join(config["output"]["checkpoint_dir"], f"baseline_{mix_name}")
        best_path = os.path.join(ckpt_dir, "final.pt")

        if not os.path.exists(best_path):
            logger.warning(f"  未找到 checkpoint: {best_path}")
            continue

        set_seed(42)
        model = build_model(config["baseline_model"])
        ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(evaluator.device)

        # 在各组验证集上评估
        mix_result = baseline_results.get(mix_name, {})

        # 使用该 mix 自己的验证集
        _, val_loader, _ = load_mixture_data(
            config, mix_name, config["baseline_training"]["micro_batch_size"]
        )
        eval_res = evaluator.compute_ppl_on_loader(model, val_loader)
        mix_result["val_ppl_own"] = eval_res["ppl"]

        # 分析训练稳定性
        loss_history = mix_result.get("loss_history", [])
        stability = evaluator.analyze_training_stability(loss_history)
        mix_result["stability"] = stability

        results[mix_name] = mix_result
        logger.info(f"  val_ppl={eval_res['ppl']:.1f}, spikes={stability.get('spike_count', 0)}")

    # 生成报告
    report_path = evaluator.generate_comparison_report(results, "reports")
    logger.info(f"\n评估报告: {report_path}")