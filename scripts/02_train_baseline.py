"""
步骤2：训练 3 个 Baseline 模型（分别在 Mix A/B/C 上）
=====================================================
这是 Mixture 评估实验的核心步骤。
3 个模型使用完全相同的架构和超参，唯一变量是 Data Mixture。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, setup_logging, set_seed, ensure_dirs, count_parameters
from src.model import build_model
from src.dataset import load_mixture_data
from src.trainer import Trainer


if __name__ == "__main__":
    logger = setup_logging(log_file="logs/02_train_baseline.log")
    config = load_config()
    ensure_dirs(config)

    train_cfg = config["baseline_training"]
    model_cfg = config["baseline_model"]
    wandb_cfg = config.get("wandb", {})

    mixtures = ["mix_a", "mix_b", "mix_c"]
    all_results = {}

    for mix_name in mixtures:
        logger.info(f"\n{'='*60}")
        logger.info(f"训练 Baseline: {mix_name}")
        logger.info(f"{'='*60}")

        # 固定种子确保模型初始参数完全一致
        set_seed(train_cfg["seed"])

        # 构建模型（每次重新创建，确保初始参数一致）
        model = build_model(model_cfg)

        # 加载数据
        train_loader, val_loader, meta = load_mixture_data(
            config, mix_name, train_cfg["micro_batch_size"]
        )
        logger.info(f"  数据: {meta}")

        # 训练
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=train_cfg,
            run_name=f"baseline_{mix_name}",
            wandb_config=wandb_cfg,
        )

        ckpt_dir = os.path.join(config["output"]["checkpoint_dir"], f"baseline_{mix_name}")
        result = trainer.train(checkpoint_dir=ckpt_dir)
        all_results[mix_name] = result

        logger.info(f"  结果: val_loss={result['best_val_loss']:.4f}, "
                    f"ppl={result['best_val_ppl']:.1f}")

    # 保存汇总
    import json
    summary_path = "reports/baseline_results.json"
    os.makedirs("reports", exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"\n所有 Baseline 训练完成！结果: {summary_path}")