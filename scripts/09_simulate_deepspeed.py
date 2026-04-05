"""DeepSpeed | torchrun --nproc_per_node=2 --master_port=29502 scripts/09_simulate_deepspeed.py --zero_stage 1"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero_stage", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    args, _ = parser.parse_known_args()

    config = load_config()
    ensure_dirs(config)

    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        from src.distributed_deepspeed import print_memory_comparison
        c = config["baseline_model"]
        V, D, L, I = c["vocab_size"], c["hidden_size"], c["n_layers"], c["intermediate_size"]
        print_memory_comparison(V*D + L*(4*D*D + 3*D*I + 2*D) + D, world_size=2)

    from src.distributed_deepspeed import run_deepspeed_training
    mix = config["data"]["mixtures"]["mix_b"]
    t = config["baseline_training"].copy()
    t["max_steps"] = 200

    run_deepspeed_training(config["baseline_model"], mix["train_bin"], mix["train_idx"],
                            t, f"configs/ds_zero{args.zero_stage}.json",
                            args.zero_stage, "reports/deepspeed_results.json")