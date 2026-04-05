"""
mini_pretrain.src
=================
Mini 基座模型预训练系统 - 核心模块包

模块列表：
- utils:              通用工具（配置/日志/种子）
- model:              手写 Decoder-Only Transformer（RoPE + RMSNorm + SwiGLU）
- dataset:            memmap 数据加载器
- trainer:            预训练循环（混合精度/梯度累积/稳定性监控）
- lr_scheduler:       学习率调度器（warmup + cosine decay）
- evaluator:          验证集评估
- memory_profiler:    显存/吞吐分析
- distributed_ddp:    DDP 分布式训练模拟
- distributed_fsdp:   FSDP 分布式训练模拟
"""