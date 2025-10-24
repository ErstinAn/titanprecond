# 文档索引 / Documentation Index

本目录包含运行 nanochat 训练脚本的所有文档。

This directory contains all documentation for running nanochat training scripts.

---

## 📚 文档列表 / Document List

### 🚀 开始使用 / Getting Started

1. **[FOR_COLLABORATORS.md](FOR_COLLABORATORS.md)** ⭐ **从这里开始！**
   - 最简洁的上手指南
   - 适合新用户和合作者
   - 包含所有必要步骤

2. **[QUICKSTART.md](QUICKSTART.md)**
   - 中英文快速开始指南
   - 训练脚本使用说明
   - 学习率自定义方法

### 🔧 环境配置 / Environment Setup

3. **[SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md)**
   - 详细的环境配置指南
   - Rust 工具链安装
   - rustbpe 编译说明
   - 完整的故障排查指南

4. **[README_SETUP.md](README_SETUP.md)**
   - 环境配置概览
   - 快速配置步骤
   - 常见问题解答

### 📖 技术文档 / Technical Documentation

5. **[README_INTEGRATION.md](README_INTEGRATION.md)**
   - 项目架构说明
   - 代码修改记录
   - SpectralMuon 和 SCALE 优化器详解
   - DDP 支持说明

6. **[README.md](README.md)**
   - 原始 nanochat README
   - Andrej Karpathy 的项目说明

---

## 🛠️ 脚本和工具 / Scripts and Tools

### 自动化脚本 / Automation Scripts

- **`setup_rustbpe.sh`** - 一键环境配置脚本
  ```bash
  ./setup_rustbpe.sh
  ```

- **`test_environment.py`** - 环境验证脚本
  ```bash
  python test_environment.py
  ```

### 训练脚本 / Training Scripts

- **`slurm_muon_adamw.sh`** - Baseline (Muon + AdamW)
  ```bash
  sbatch slurm_muon_adamw.sh [matrix_lr] [embedding_lr] [unembedding_lr]
  ```

- **`slurm_spectral_scale.sh`** - Our method (SpectralMuon + SCALE)
  ```bash
  sbatch slurm_spectral_scale.sh [matrix_lr] [embedding_lr] [unembedding_lr] [retraction]
  ```

---

## 📋 推荐阅读顺序 / Recommended Reading Order

### 对于新用户 / For New Users

1. ✅ [FOR_COLLABORATORS.md](FOR_COLLABORATORS.md) - 快速上手
2. ✅ [QUICKSTART.md](QUICKSTART.md) - 学习如何运行训练
3. ✅ [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md) - 遇到问题时查看

### 对于开发者 / For Developers

1. ✅ [README_INTEGRATION.md](README_INTEGRATION.md) - 了解代码架构
2. ✅ [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md) - 深入了解环境配置
3. ✅ [QUICKSTART.md](QUICKSTART.md) - 参数和配置详解

---

## 🎯 按任务查找 / Find by Task

### 我想开始训练 / I want to start training
→ [FOR_COLLABORATORS.md](FOR_COLLABORATORS.md)

### 我遇到了 rustbpe 错误 / I got a rustbpe error
→ [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md) - 故障排查章节

### 我想自定义学习率 / I want to customize learning rates
→ [QUICKSTART.md](QUICKSTART.md) - 参数说明章节

### 我想了解优化器工作原理 / I want to understand how optimizers work
→ [README_INTEGRATION.md](README_INTEGRATION.md) - Optimizer 详解章节

### 我使用的不是默认 Python 环境 / I'm not using the default Python environment
→ [FOR_COLLABORATORS.md](FOR_COLLABORATORS.md) - 第一步和第三步

### 我想查看 WandB 日志 / I want to check WandB logs
→ [QUICKSTART.md](QUICKSTART.md) - WandB 配置章节

---

## 📁 文件结构 / File Structure

```
nanochat_train/
├── 📄 文档 / Documentation
│   ├── FOR_COLLABORATORS.md      ⭐ 从这里开始
│   ├── QUICKSTART.md              快速开始
│   ├── SETUP_ENVIRONMENT.md       环境配置
│   ├── README_SETUP.md            配置概览
│   ├── README_INTEGRATION.md      技术文档
│   ├── README_DOCS.md             本文档
│   └── README.md                  原始 README
│
├── 🔧 脚本 / Scripts
│   ├── setup_rustbpe.sh           环境配置脚本
│   ├── test_environment.py        环境测试脚本
│   ├── slurm_muon_adamw.sh        Baseline 训练
│   └── slurm_spectral_scale.sh    Our method 训练
│
├── 📦 源代码 / Source Code
│   ├── nanochat/                  核心包
│   │   ├── gpt.py                GPT 模型
│   │   ├── spectral_muon.py      SpectralMuon 优化器
│   │   ├── scale.py              SCALE 优化器
│   │   └── ...
│   ├── scripts/
│   │   ├── train_muon_adamw.py   Baseline 训练脚本
│   │   └── train_spectral_scale.py  Our method 训练脚本
│   └── rustbpe/                  Rust BPE tokenizer
│
└── 📊 输出 / Output
    └── logs/                      训练日志
```

---

## 💡 常见任务快速参考 / Quick Reference for Common Tasks

### 首次设置 / First-time Setup
```bash
cd /u/kan1/Manifold_Muon/nanochat_train
# 1. 加载你的 Python 环境
module load python/miniforge3_pytorch/2.7.0  # 或你的环境
# 2. 运行配置脚本
./setup_rustbpe.sh
```

### 运行训练 / Run Training
```bash
# Baseline
sbatch slurm_muon_adamw.sh

# Our method
sbatch slurm_spectral_scale.sh
```

### 自定义学习率 / Custom Learning Rates
```bash
# 格式: matrix_lr embedding_lr unembedding_lr
sbatch slurm_muon_adamw.sh 0.015 0.18 0.003
sbatch slurm_spectral_scale.sh 0.025 0.22 0.005 landing
```

### 查看日志 / View Logs
```bash
ls -lt logs/
tail -f logs/muon_adamw_<jobid>.out
```

### 测试环境 / Test Environment
```bash
python test_environment.py
```

---

## ❓ FAQ

**Q: 我应该先读哪个文档？**

A: 如果你是新用户，从 [FOR_COLLABORATORS.md](FOR_COLLABORATORS.md) 开始。

**Q: rustbpe 是什么？**

A: rustbpe 是用 Rust 编写的高性能 BPE tokenizer，需要编译后才能使用。详见 [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md)。

**Q: 我的 Python 环境和默认的不同怎么办？**

A: 没问题！查看 [FOR_COLLABORATORS.md](FOR_COLLABORATORS.md) 第一步和第三步。

**Q: 如何更改学习率？**

A: 在提交 SLURM 任务时传递参数，详见 [QUICKSTART.md](QUICKSTART.md)。

**Q: DDP 是否支持？**

A: 完全支持！默认使用 4-GPU DDP，详见 [README_INTEGRATION.md](README_INTEGRATION.md)。

---

**最后更新 / Last updated**: 2025-10-23
