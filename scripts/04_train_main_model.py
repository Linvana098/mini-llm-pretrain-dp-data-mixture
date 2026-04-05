"""步骤4：训练主模型（在最优 Mixture 上）"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, setup_logging, set_seed, ensure_dirs
from src.model import build_model
from src.dataset import load_mixture_data
from src.trainer import Trainer

if __name__ == "__main__":
    logger = setup_logging(log_file="logs/04_train_main.log")
    config = load_config()
    ensure_dirs(config)

    # 自动选择最优 Mixture（根据 baseline 评估结果）
    baseline_path = "reports/baseline_results.json"
    if os.path.exists(baseline_path):
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline_results = json.load(f)
        best_mix = min(baseline_results.keys(),
                       key=lambda k: baseline_results[k].get("best_val_loss", 999))
        logger.info(f"最优 Mixture: {best_mix} (val_loss={baseline_results[best_mix]['best_val_loss']:.4f})")
    else:
        best_mix = "mix_b"
        logger.info(f"未找到 baseline 结果，默认使用 {best_mix}")

    train_cfg = config["main_training"]
    model_cfg = config["main_model"]
    wandb_cfg = config.get("wandb", {})

    set_seed(train_cfg["seed"])
    model = build_model(model_cfg)

    train_loader, val_loader, meta = load_mixture_data(
        config, best_mix, train_cfg["micro_batch_size"]
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_cfg,
        run_name=f"main_model_{best_mix}",
        wandb_config=wandb_cfg,
    )

    ckpt_dir = os.path.join(config["output"]["checkpoint_dir"], "main_model")
    result = trainer.train(checkpoint_dir=ckpt_dir)

    logger.info(f"\n主模型训练完成: val_loss={result['best_val_loss']:.4f}")