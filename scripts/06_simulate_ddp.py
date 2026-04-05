"""DDP | torchrun --nproc_per_node=2 --master_port=29500 scripts/06_simulate_ddp.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs
from src.distributed_ddp import run_ddp_training

if __name__ == "__main__":
    config = load_config()
    ensure_dirs(config)
    mix = config["data"]["mixtures"]["mix_b"]
    t = config["baseline_training"].copy()
    t["max_steps"] = 200

    run_ddp_training(config["baseline_model"], mix["train_bin"], mix["train_idx"],
                      t, "reports/ddp_results.json")