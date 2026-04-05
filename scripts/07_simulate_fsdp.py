"""FSDP | torchrun --nproc_per_node=2 --master_port=29501 scripts/07_simulate_fsdp.py --strategy FULL_SHARD"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs
from src.distributed_fsdp import run_fsdp_training

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="FULL_SHARD",
                        choices=["NO_SHARD", "SHARD_GRAD_OP", "FULL_SHARD"])
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    args = parser.parse_args()

    config = load_config()
    ensure_dirs(config)
    mix = config["data"]["mixtures"]["mix_b"]
    t = config["baseline_training"].copy()
    t["max_steps"] = 200

    run_fsdp_training(config["baseline_model"], mix["train_bin"], mix["train_idx"],
                       t, args.strategy, "reports/fsdp_results.json")