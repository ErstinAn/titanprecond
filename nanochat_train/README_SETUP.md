# nanochat_train 环境配置

为了让你的合作者能够顺利运行训练代码，需要先配置 rustbpe 环境。

To enable your collaborators to run the training code, they need to set up the rustbpe environment first.

---

## 📋 文档索引 / Documentation Index

1. **[SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md)** - 详细的环境配置指南
   - Rust 工具链安装
   - rustbpe 编译和安装
   - 故障排查
   - 技术细节

2. **[QUICKSTART.md](QUICKSTART.md)** - 快速开始指南
   - 如何运行训练脚本
   - 学习率自定义
   - WandB 配置
   - Optimizer 详解

3. **[README_INTEGRATION.md](README_INTEGRATION.md)** - 项目集成说明
   - 代码架构
   - 修改记录
   - DDP 说明

---

## ⚡ 快速配置 / Quick Setup

### 第一步：运行配置脚本

```bash
cd /u/kan1/Manifold_Muon/nanochat_train
./setup_rustbpe.sh
```

这个脚本会自动：
- 安装 Rust 工具链
- 安装 maturin 和 patchelf
- 编译 rustbpe
- 安装所有依赖

**只需运行一次！**

This script will automatically:
- Install Rust toolchain
- Install maturin and patchelf
- Build rustbpe
- Install all dependencies

**Run only once!**

### 第二步：提交训练任务

```bash
# Baseline: Muon + AdamW
sbatch slurm_muon_adamw.sh

# Our method: SpectralMuon + SCALE
sbatch slurm_spectral_scale.sh
```

---

## 🔧 配置脚本说明 / Setup Script Details

### setup_rustbpe.sh

自动化配置脚本，包含以下步骤：

Automated setup script with the following steps:

1. **加载 Python 模块** / Load Python module
   ```bash
   module load python/miniforge3_pytorch/2.7.0
   ```

2. **安装 Rust 工具链** / Install Rust toolchain
   ```bash
   curl https://sh.rustup.rs | sh -s -- -y
   ```

3. **安装 Python 构建工具** / Install Python build tools
   ```bash
   pip install --user maturin patchelf
   ```

4. **编译 rustbpe** / Build rustbpe
   ```bash
   cd rustbpe
   maturin build --release
   ```

5. **安装 rustbpe wheel** / Install rustbpe wheel
   ```bash
   pip install --user target/wheels/nanochat-*.whl
   ```

---

## ✅ 验证安装 / Verify Installation

运行配置脚本后，会自动验证安装：

After running the setup script, it will automatically verify the installation:

```bash
python -c "import rustbpe; print('✓ rustbpe import successful')"
python -c "from nanochat.tokenizer import get_tokenizer; print('✓ nanochat.tokenizer import successful')"
```

如果看到 ✓ 标记，说明安装成功！

If you see ✓ marks, the installation is successful!

---

## 📦 依赖说明 / Dependencies

### 系统模块 / System Modules

```bash
module load python/miniforge3_pytorch/2.7.0
```

### Rust 工具链 / Rust Toolchain

- **rustc**: Rust 编译器
- **cargo**: Rust 包管理器
- **安装位置**: `~/.cargo/`

### Python 包 / Python Packages

通过 rustbpe wheel 自动安装：

Automatically installed via rustbpe wheel:

- datasets >= 4.0.0
- fastapi >= 0.117.1
- numpy == 1.26.4
- psutil >= 7.1.0
- tiktoken >= 0.11.0
- torch >= 2.8.0
- wandb >= 0.21.3
- 等等 / etc.

---

## 🚨 常见问题 / Common Issues

### 问题 1: rustc: command not found

**解决方案**:
```bash
source "$HOME/.cargo/env"
```

### 问题 2: ModuleNotFoundError: No module named 'rustbpe'

**解决方案**:
```bash
./setup_rustbpe.sh
```

### 问题 3: Permission denied

**解决方案**: 确保脚本有执行权限
```bash
chmod +x setup_rustbpe.sh
```

更多故障排查，请参考 [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md)

For more troubleshooting, see [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md)

---

## 👥 给合作者的说明 / Instructions for Collaborators

如果你的合作者需要运行这个项目：

If your collaborators need to run this project:

1. **克隆或访问代码仓库**
   ```bash
   cd /u/kan1/Manifold_Muon/nanochat_train
   ```

2. **运行配置脚本**（只需一次）
   ```bash
   ./setup_rustbpe.sh
   ```

3. **提交训练任务**
   ```bash
   sbatch slurm_muon_adamw.sh
   # 或
   sbatch slurm_spectral_scale.sh
   ```

4. **查看结果**
   - 日志: `logs/` 目录
   - WandB: `ParameterEfficient_Landing` entity

---

## 📁 关键文件 / Key Files

```
nanochat_train/
├── setup_rustbpe.sh           # 一键配置脚本
├── SETUP_ENVIRONMENT.md       # 详细环境配置文档
├── QUICKSTART.md              # 快速开始指南
├── README_SETUP.md            # 本文档
├── slurm_muon_adamw.sh        # Baseline训练脚本
├── slurm_spectral_scale.sh    # Our method训练脚本
└── rustbpe/                   # rustbpe源代码（需要编译）
```

---

## 🎯 下一步 / Next Steps

配置完成后：

After setup:

1. ✅ 阅读 [QUICKSTART.md](QUICKSTART.md) 了解如何运行训练
2. ✅ 自定义学习率进行实验
3. ✅ 在 WandB 上查看训练曲线
4. ✅ 比较 Muon+AdamW vs SpectralMuon+SCALE

---

**最后更新 / Last Updated**: 2025-10-23
**维护者 / Maintainer**: kan1
