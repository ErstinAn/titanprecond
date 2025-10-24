# 环境配置指南 / Environment Setup Guide

本文档说明如何配置 rustbpe 环境，这是运行 nanochat 训练脚本所必需的。

This document explains how to set up the rustbpe environment required for running nanochat training scripts.

---

## 快速开始 / Quick Start

### 前置要求 / Prerequisites

在运行安装脚本前，确保你有一个带 PyTorch 的 Python 环境：

Before running the setup script, ensure you have a Python environment with PyTorch:

```bash
# 选项 1: 使用系统模块 (如果可用)
module load python/miniforge3_pytorch/2.7.0

# 选项 2: 使用 conda 环境
conda activate your_pytorch_env

# 选项 3: 使用其他 Python 环境
# 确保 python 和 pip 在 PATH 中
```

### 一键安装 / One-Command Setup

```bash
cd /u/kan1/Manifold_Muon/nanochat_train
./setup_rustbpe.sh
```

这个脚本会自动完成所有配置步骤。

This script will automatically complete all setup steps.

---

## 手动安装步骤 / Manual Installation Steps

如果自动脚本失败，可以按照以下步骤手动安装：

If the automatic script fails, follow these manual steps:

### 1. 加载 Python 环境 / Load Python Environment

选择适合你系统的方式：

Choose the method that works for your system:

```bash
# 如果你的系统使用 module (HPC 环境)
module load python/miniforge3_pytorch/2.7.0

# 如果你使用 conda
conda activate your_pytorch_env

# 如果你使用 virtualenv
source /path/to/your/venv/bin/activate

# 验证 Python 和 PyTorch
python --version
python -c "import torch; print(torch.__version__)"
```

### 2. 安装 Rust 工具链 / Install Rust Toolchain

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

验证安装 / Verify installation:
```bash
rustc --version
cargo --version
```

### 3. 安装 Python 构建工具 / Install Python Build Tools

```bash
pip install --user maturin patchelf
```

- **maturin**: Rust-Python 绑定的构建系统 / Build system for Rust-Python bindings
- **patchelf**: 修改 ELF 二进制文件 / Modify ELF binaries (required for manylinux wheels)

### 4. 编译 rustbpe / Build rustbpe

```bash
cd /u/kan1/Manifold_Muon/nanochat_train/rustbpe
maturin build --release
```

这会在 `target/wheels/` 目录下生成 wheel 文件。

This will generate a wheel file in the `target/wheels/` directory.

### 5. 安装 rustbpe 包 / Install rustbpe Package

```bash
pip install --user target/wheels/nanochat-*.whl
```

### 6. 验证安装 / Verify Installation

```bash
python -c "import rustbpe; print('rustbpe works!')"
python -c "from nanochat.tokenizer import get_tokenizer; print('Tokenizer works!')"
```

如果没有报错，说明安装成功！

If no errors appear, the installation is successful!

---

## 环境变量配置 / Environment Variables

每次使用前需要配置以下环境：

Before each use, configure the following environment:

```bash
# 加载 Python 模块
module load python/miniforge3_pytorch/2.7.0

# 加载 Rust 环境（如果使用 Rust 相关工具）
source "$HOME/.cargo/env"
```

**提示**: SLURM 脚本已经自动包含这些配置，提交作业时无需手动设置。

**Tip**: SLURM scripts already include these configurations automatically.

---

## 故障排查 / Troubleshooting

### 问题 1: `rustc: command not found`

**原因**: Rust 未安装或环境变量未设置

**解决方案**:
```bash
source "$HOME/.cargo/env"
```

如果仍然失败，重新安装 Rust：
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
```

---

### 问题 2: `ModuleNotFoundError: No module named 'rustbpe'`

**原因**: rustbpe wheel 未安装

**解决方案**:
```bash
cd /u/kan1/Manifold_Muon/nanochat_train
./setup_rustbpe.sh
```

---

### 问题 3: `maturin: command not found`

**原因**: maturin 未安装或不在 PATH 中

**解决方案**:
```bash
pip install --user maturin
# 确保 ~/.local/bin 在 PATH 中
export PATH="$HOME/.local/bin:$PATH"
```

---

### 问题 4: Build 失败 - `patchelf not found`

**原因**: 缺少 patchelf 工具

**解决方案**:
```bash
pip install --user patchelf
```

---

### 问题 5: 权限错误 / Permission Error

**原因**: 尝试安装到系统目录

**解决方案**: 确保使用 `--user` 选项：
```bash
pip install --user <package>
```

---

## 关于 rustbpe / About rustbpe

**rustbpe** 是 nanochat 的 Rust 实现的 BPE (Byte Pair Encoding) tokenizer：

- **语言**: Rust (使用 PyO3 创建 Python 绑定)
- **目的**: 高性能文本分词
- **为什么需要编译**: rustbpe 是本地 Rust 代码，需要为特定平台编译
- **平台**: 本项目编译目标为 `manylinux_2_28_aarch64` (ARM64 Linux)

**rustbpe** is nanochat's Rust-based BPE (Byte Pair Encoding) tokenizer:

- **Language**: Rust (with PyO3 Python bindings)
- **Purpose**: High-performance text tokenization
- **Why compilation is needed**: rustbpe is native Rust code that must be compiled for the specific platform
- **Platform**: This project compiles for `manylinux_2_28_aarch64` (ARM64 Linux)

---

## 依赖版本 / Dependency Versions

安装 rustbpe 时会自动安装以下依赖：

The following dependencies are installed automatically with rustbpe:

- `datasets >= 4.0.0`
- `fastapi >= 0.117.1`
- `files-to-prompt >= 0.6`
- `numpy == 1.26.4`
- `psutil >= 7.1.0`
- `regex >= 2025.9.1`
- `setuptools >= 80.9.0`
- `tiktoken >= 0.11.0`
- `tokenizers >= 0.22.0`
- `torch >= 2.8.0`
- `uvicorn >= 0.36.0`
- `wandb >= 0.21.3`

**注意**: torch 版本可能与系统 PyTorch 不完全兼容，但不影响训练脚本运行。

**Note**: torch version may not be fully compatible with system PyTorch, but this doesn't affect training scripts.

---

## 仅首次配置 / One-Time Setup

rustbpe 环境配置**只需要做一次**：

The rustbpe environment setup is **only needed once**:

1. 第一次使用时运行 `./setup_rustbpe.sh`
2. 之后只需加载 Python 模块即可使用

Steps:
1. Run `./setup_rustbpe.sh` on first use
2. Afterwards, just load the Python module to use

---

## 与合作者共享 / Sharing with Collaborators

如果你的合作者需要运行训练脚本：

If your collaborators need to run training scripts:

1. **共享此文档** / Share this document
2. **让他们运行** / Have them run:
   ```bash
   cd /u/kan1/Manifold_Muon/nanochat_train
   ./setup_rustbpe.sh
   ```
3. **完成！** / Done!

他们只需要运行一次配置脚本。

They only need to run the setup script once.

---

## 验证环境 / Verify Environment

运行以下命令验证所有依赖正确安装：

Run the following commands to verify all dependencies are correctly installed:

```bash
# 检查 Rust
rustc --version
cargo --version

# 检查 Python 包
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import rustbpe; print('rustbpe: OK')"
python -c "from nanochat.tokenizer import get_tokenizer; print('nanochat.tokenizer: OK')"
python -c "import wandb; print(f'wandb: {wandb.__version__}')"

# 检查 maturin
maturin --version
```

所有命令都应该成功执行，没有错误。

All commands should execute successfully without errors.

---

## 技术细节 / Technical Details

### Rust 工具链位置 / Rust Toolchain Location

- **安装目录**: `~/.cargo/`
- **二进制文件**: `~/.cargo/bin/`
- **环境配置**: `~/.cargo/env`

### rustbpe 编译输出 / rustbpe Build Output

- **Wheel 位置**: `/u/kan1/Manifold_Muon/nanochat_train/rustbpe/target/wheels/`
- **Wheel 名称**: `nanochat-0.1.0-cp312-cp312-manylinux_2_28_aarch64.whl`
- **Python 版本**: 3.12
- **平台**: manylinux_2_28 (GLIBC 2.28+), ARM64

### 构建系统 / Build System

- **Maturin**: 使用 PyO3 构建 Rust-Python 绑定
- **PolarExpress 优化**: rustbpe 使用高性能 Rust 实现
- **Release 模式**: 使用 `--release` 获得最佳性能

---

## 联系支持 / Contact Support

如果遇到问题，请检查：

If you encounter issues, please check:

1. Python 模块是否正确加载
2. Rust 环境变量是否设置
3. 错误日志中的具体错误信息

并参考上面的"故障排查"部分。

And refer to the "Troubleshooting" section above.

---

**最后更新 / Last Updated**: 2025-10-23
