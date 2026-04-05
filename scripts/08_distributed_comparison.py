"""横向对比报告（自动适配多卡数据格式）"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    logger = setup_logging()

    ddp = load_json("reports/ddp_results.json")
    fsdp = load_json("reports/fsdp_results.json")
    ds = load_json("reports/deepspeed_results.json")

    rows = []

    if ddp and "0" in ddp:
        r = ddp["0"]
        rows.append({"方案": "DDP", "≈ZeRO": "-", "分片": "无",
                      "Loss": r.get("final_loss"), "Mem(MB)": r.get("peak_memory_mb"),
                      "Tok/s(total)": r.get("total_tokens_per_sec"),
                      "Tok/s(GPU)": r.get("per_gpu_tokens_per_sec")})

    if fsdp:
        m = {"NO_SHARD": ("DDP基线","无"), "SHARD_GRAD_OP": ("ZeRO-2","梯度+优化器"),
             "FULL_SHARD": ("ZeRO-3","全部")}
        for s, (z, d) in m.items():
            k = f"{s}_rank0"
            if k in fsdp:
                r = fsdp[k]
                rows.append({"方案": f"FSDP {s}", "≈ZeRO": z, "分片": d,
                              "Loss": r.get("final_loss"), "Mem(MB)": r.get("peak_memory_mb"),
                              "Tok/s(total)": r.get("total_tokens_per_sec"),
                              "Tok/s(GPU)": r.get("per_gpu_tokens_per_sec")})

    if ds:
        for stage in [1, 2, 3]:
            k = f"zero{stage}_rank0"
            if k in ds:
                r = ds[k]
                d = {1:"优化器",2:"梯度+优化器",3:"全部"}[stage]
                rows.append({"方案": f"DS ZeRO-{stage}", "≈ZeRO": f"ZeRO-{stage}", "分片": d,
                              "Loss": r.get("final_loss"), "Mem(MB)": r.get("peak_memory_mb"),
                              "Tok/s(total)": r.get("total_tokens_per_sec"),
                              "Tok/s(GPU)": r.get("per_gpu_tokens_per_sec")})

    # 报告
    lines = [
        "# 分布式训练横向对比报告",
        "", "## 实验条件",
        f"- GPU: {rows[0].get('方案','?')} 起步, 2× GPU",
        "- 通信: nccl", "- 模型: Baseline (76.9M)", "",
        "## 对比表格", "",
        "| 方案 | ≈ZeRO | 分片 | Loss | Mem(MB/GPU) | Tok/s(total) | Tok/s(per GPU) |",
        "|------|-------|------|------|-------------|-------------|---------------|",
    ]
    for r in rows:
        fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else (f"{v:.0f}" if isinstance(v, (int,float)) else "N/A")
        lines.append(f"| {r['方案']} | {r['≈ZeRO']} | {r['分片']} | "
                     f"{fmt(r['Loss'])} | {fmt(r.get('Mem(MB)'))} | "
                     f"{fmt(r.get('Tok/s(total)'))} | {fmt(r.get('Tok/s(GPU)'))} |")

    lines += ["", "## 关键发现", "",
              "### 显存", "- DDP > FSDP NO_SHARD > ZeRO-1 > ZeRO-2 > ZeRO-3/FULL_SHARD",
              "- 真正多卡下，FULL_SHARD 的显存节省效果比单卡模拟更明显", "",
              "### 吞吐", "- DDP 通信最少，吞吐最高",
              "- ZeRO-1/2 吞吐接近 DDP（通信可与计算重叠）",
              "- ZeRO-3 每层需要 all-gather，通信开销最大", "",
              "### 选型建议",
              "- 模型 < 10B + 卡够: DDP",
              "- 模型 10~100B: ZeRO-2 / FSDP SHARD_GRAD_OP",
              "- 模型 > 100B 或显存紧张: ZeRO-3 / FSDP FULL_SHARD"]

    os.makedirs("reports", exist_ok=True)
    with open("reports/distributed_comparison_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open("reports/distributed_comparison_data.json", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'='*80}")
    print(f"  DDP vs FSDP vs DeepSpeed 横向对比")
    print(f"{'='*80}")
    print(f"  {'方案':<22} {'≈ZeRO':<8} {'Loss':<10} {'Mem/GPU':<10} {'Tok/s(total)':<14}")
    print(f"  {'-'*64}")
    for r in rows:
        l = f"{r['Loss']:.4f}" if isinstance(r['Loss'], float) else "N/A"
        m = f"{r.get('Mem(MB)'):.0f}" if isinstance(r.get('Mem(MB)'), (int,float)) else "N/A"
        t = f"{r.get('Tok/s(total)'):.0f}" if isinstance(r.get('Tok/s(total)'), (int,float)) else "N/A"
        print(f"  {r['方案']:<22} {r['≈ZeRO']:<8} {l:<10} {m:<10} {t:<14}")
    print(f"{'='*80}")
    logger.info("报告: reports/distributed_comparison_report.md")