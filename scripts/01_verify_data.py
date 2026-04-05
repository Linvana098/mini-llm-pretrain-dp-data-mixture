"""步骤1：验证项目1输出的数据完整性"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, setup_logging, ensure_dirs

if __name__ == "__main__":
    logger = setup_logging(log_file="logs/01_verify_data.log")
    config = load_config()
    ensure_dirs(config)

    logger.info("步骤1: 验证项目1输出数据")

    # 检查 Tokenizer
    tok_path = config["data"]["tokenizer_path"]
    assert os.path.exists(tok_path), f"Tokenizer 未找到: {tok_path}"
    logger.info(f"  ✅ Tokenizer: {tok_path}")

    # 检查每组 Mixture
    for mix_name, mix_cfg in config["data"]["mixtures"].items():
        for key in ["train_bin", "train_idx", "valid_bin", "valid_idx"]:
            path = mix_cfg[key]
            assert os.path.exists(path), f"{mix_name} {key} 未找到: {path}"

        # 读取元数据
        with open(mix_cfg["train_idx"], "r", encoding="utf-8") as f:
            meta = json.load(f)

        shape = tuple(meta["shape"])
        dtype_str = meta.get("dtype", "uint16")
        dtype = np.uint16 if "16" in dtype_str else np.uint32
        data = np.memmap(mix_cfg["train_bin"], dtype=dtype, mode="r", shape=shape)

        n_seqs, seq_len = shape
        n_tokens = n_seqs * seq_len

        logger.info(f"  ✅ {mix_name}: {n_seqs} 序列 × {seq_len} = {n_tokens/1e6:.1f}M tokens")

    logger.info("数据验证完成！")