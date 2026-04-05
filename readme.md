```
mini_pretrain/
│
├── README.md                           # 项目说明
├── requirements.txt                    # 依赖
├── .gitignore
│
├── configs/
│   ├── ds_zero1.json                   # DeepSpeed ZeRO-1 配置文件
│   ├── ds_zero2.json                   # DeepSpeed ZeRO-2 配置文件
│   ├── ds_zero3.json                   # DeepSpeed ZeRO-3 配置文件
│   └── train_config.yaml               # 全局训练配置
│
├── scripts/                            # 按顺序执行的脚本
│   ├── 01_verify_data.py               # 验证项目1输出数据
│   ├── 02_train_baseline.py            # 训练 3 个 Baseline（Mix A/B/C）
│   ├── 03_evaluate_mixtures.py         # Mixture 评估对比
│   ├── 04_train_main_model.py          # 训练主模型（最优 Mix）
│   ├── 05_memory_benchmark.py          # 显存/吞吐对比实验
│   ├── 06_simulate_ddp.py              # 单机双卡 DDP
│   ├── 07_simulate_fsdp.py             # 单机双卡 FSDP
│   ├── 08_generate_report.py           # 生成分布式实验报告
│   └── 09_simulate_deepspeed.py        # 单机双卡 DeepSpeed
│
├── src/                                # 核心模块
│   ├── __init__.py
│   ├── utils.py                        # 通用工具
│   ├── model.py                        # 手写 Transformer Decoder-Only
│   ├── dataset.py                      # memmap 数据加载
│   ├── trainer.py                      # 训练循环
│   ├── lr_scheduler.py                 # 学习率调度器
│   ├── evaluator.py                    # 评估模块
│   ├── memory_profiler.py              # 显存分析
│   ├── distributed_ddp.py              # DDP
│   ├── distributed_fsdp.py             # FSDP
│   └── distributed_deepspeed.py        # DeepSpeed
│
├── checkpoints/                        # 模型检查点
│   ├── baseline_mix_a/
│   ├── baseline_mix_b/
│   ├── baseline_mix_c/
│   └── main_model/
│
├── logs/                               # 训练日志
│
└── reports/                            # 实验报告
    ├── mixture_evaluation_report.md
    ├── memory_benchmark_report.md
    └── distributed_comparison_report.md
```