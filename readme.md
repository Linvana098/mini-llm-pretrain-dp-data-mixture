```
mini_pretrain/
│
├── README.md                           # 项目说明
├── requirements.txt                    # 依赖
├── setup_env.bat                       # Windows 一键安装
├── .gitignore
│
├── configs/
│   └── train_config.yaml               # 全局训练配置
│
├── scripts/                            # 按顺序执行的脚本
│   ├── 01_verify_data.py               # 验证项目1输出数据
│   ├── 02_train_baseline.py            # 训练 3 个 Baseline（Mix A/B/C）
│   ├── 03_evaluate_mixtures.py         # Mixture 评估对比
│   ├── 04_train_main_model.py          # 训练主模型（最优 Mix）
│   ├── 05_memory_benchmark.py          # 显存/吞吐对比实验
│   ├── 06_simulate_ddp.py              # 单卡模拟 DDP
│   ├── 07_simulate_fsdp.py             # 单卡模拟 FSDP
│   ├── 08_generate_report.py           # 生成实验报告
│   └── run_all.py                      # 一键运行
│
├── src/                                # 核心模块
│   ├── __init__.py
│   ├── utils.py                        # 通用工具
│   ├── model.py                        # 手写 Transformer（核心）
│   ├── dataset.py                      # memmap 数据加载
│   ├── trainer.py                      # 训练循环（核心）
│   ├── lr_scheduler.py                 # 学习率调度器
│   ├── evaluator.py                    # 评估模块
│   ├── memory_profiler.py              # 显存分析
│   ├── distributed_ddp.py              # DDP 模拟（详细注释）
│   └── distributed_fsdp.py            # FSDP 模拟（详细注释）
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
    └── figures/
```