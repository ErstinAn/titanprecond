# 给合作者的安装说明 / Instructions for Collaborators

欢迎！本文档帮助你快速配置环境以运行 nanochat 训练脚本。

Welcome! This document will help you quickly set up the environment to run nanochat training scripts.

---

## 第一步：准备 Python 环境 / Step 1: Prepare Python Environment

你需要一个安装了 **PyTorch** 的 Python 环境。选择下面适合你的方式：

You need a Python environment with **PyTorch** installed. Choose the method that works for you:

### 选项 A: HPC 系统 (使用 module)

```bash
# 查看可用的 Python 模块
module avail python

# 加载一个带 PyTorch 的模块 (示例)
module load python/miniforge3_pytorch/2.7.0

# 或者你系统上的其他 PyTorch 模块
module load pytorch/latest
```

### 选项 B: Conda 环境

```bash
# 如果还没有环境，创建一个
conda create -n nanochat python=3.12 pytorch -c pytorch

# 激活环境
conda activate nanochat
```

### 选项 C: 使用现有 Python 环境

```bash
# 确保已经安装 PyTorch
pip install torch

# 或使用 virtualenv
source /path/to/your/venv/bin/activate
```

### 验证环境 / Verify Environment

运行以下命令确认 Python 和 PyTorch 可用：

Run these commands to confirm Python and PyTorch are available:

```bash
python --version
python -c "import torch; print('PyTorch version:', torch.__version__)"
```

如果这两个命令都成功，继续下一步！

If both commands succeed, proceed to the next step!

---

## 第二步：运行安装脚本 / Step 2: Run Setup Script

```bash
# 进入项目目录
cd /u/kan1/Manifold_Muon/nanochat_train

# 运行一键安装脚本
./setup_rustbpe.sh
```

这个脚本会自动：
- 安装 Rust 工具链到 `~/.cargo/`
- 安装 maturin 和 patchelf
- 编译 rustbpe (Rust-based BPE tokenizer)
- 安装所有 Python 依赖

This script will automatically:
- Install Rust toolchain to `~/.cargo/`
- Install maturin and patchelf
- Build rustbpe (Rust-based BPE tokenizer)
- Install all Python dependencies

**预计时间 / Estimated time**: 5-10 分钟 / minutes

**只需运行一次 / Run only once**！

---

## 第三步：更新 SLURM 脚本 / Step 3: Update SLURM Scripts

如果你使用的 Python 环境与默认不同，需要修改 SLURM 脚本。

If you're using a different Python environment than the default, you need to modify the SLURM scripts.

### 找到并编辑以下行 / Find and edit this line:

在 `slurm_muon_adamw.sh` 和 `slurm_spectral_scale.sh` 中：

In `slurm_muon_adamw.sh` and `slurm_spectral_scale.sh`:

```bash
# 原始 / Original:
module load python/miniforge3_pytorch/2.7.0

# 改成你的环境 / Change to your environment:
# 选项 1: 其他 module
module load your/python/module

# 选项 2: conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate nanochat

# 选项 3: virtualenv
source /path/to/your/venv/bin/activate
```

---

## 第四步：运行训练 / Step 4: Run Training

现在你可以提交训练任务了！

Now you can submit training jobs!

### Baseline: Muon + AdamW

```bash
# 使用默认学习率
sbatch slurm_muon_adamw.sh

# 自定义学习率 (matrix_lr, embedding_lr, unembedding_lr)
sbatch slurm_muon_adamw.sh 0.02 0.2 0.004
```

### Our Method: SpectralMuon + SCALE

```bash
# 使用默认学习率和 msign retraction
sbatch slurm_spectral_scale.sh

# 自定义学习率和 retraction 方法
sbatch slurm_spectral_scale.sh 0.02 0.2 0.004 landing
```

---

## 查看结果 / Check Results

### 查看日志 / View Logs

```bash
# 列出所有日志
ls -lt logs/

# 实时查看训练日志
tail -f logs/muon_adamw_<jobid>.out
tail -f logs/spectral_scale_<jobid>.out
```

### WandB

训练曲线会自动上传到 WandB：

Training curves are automatically uploaded to WandB:

- **Entity**: `ParameterEfficient_Landing`
- **Projects**:
  - `nanochat_muon_adamw` (Baseline)
  - `nanochat_spectral_scale` (Our method)

---

## 故障排查 / Troubleshooting

### 问题 1: `ModuleNotFoundError: No module named 'rustbpe'`

**解决 / Solution**:
```bash
# 确保你的 Python 环境已激活
python -c "import sys; print(sys.executable)"

# 重新运行安装脚本
./setup_rustbpe.sh
```

### 问题 2: `rustc: command not found`

**解决 / Solution**:
```bash
source ~/.cargo/env
```

安装脚本应该会自动设置这个，但如果你开了新的 shell 会话，需要重新加载。

The setup script should set this automatically, but you may need to reload it in a new shell session.

### 问题 3: SLURM 任务失败

**检查 / Check**:
1. 错误日志: `logs/*.err`
2. Python 环境是否正确加载
3. GPU 资源是否可用

```bash
# 查看错误日志
cat logs/muon_adamw_<jobid>.err

# 检查作业状态
squeue -u $USER
```

### 问题 4: Python 环境不匹配

如果你看到 PyTorch 版本冲突：

If you see PyTorch version conflicts:

```bash
# 检查当前环境
python -c "import torch; print(torch.__version__)"

# 确保 SLURM 脚本使用相同的环境
# 编辑 slurm_*.sh 文件中的 module load 行
```

---

## 需要帮助? / Need Help?

1. **详细文档 / Detailed docs**:
   - [SETUP_ENVIRONMENT.md](SETUP_ENVIRONMENT.md) - 完整安装指南
   - [QUICKSTART.md](QUICKSTART.md) - 快速开始指南

2. **测试环境 / Test environment**:
   ```bash
   python test_environment.py
   ```

3. **查看示例配置 / Check example configs**:
   ```bash
   cat slurm_muon_adamw.sh
   cat slurm_spectral_scale.sh
   ```

---

## 核心要点 / Key Points

✅ **只需配置一次**: rustbpe 环境只需要安装一次

✅ **Setup once**: rustbpe environment only needs to be set up once

✅ **灵活的 Python 环境**: 可以使用任何带 PyTorch 的 Python 环境

✅ **Flexible Python environment**: Can use any Python environment with PyTorch

✅ **简单的学习率自定义**: 通过命令行参数轻松调整

✅ **Easy LR customization**: Adjust learning rates via command-line arguments

✅ **自动 WandB 日志**: 训练曲线自动上传

✅ **Automatic WandB logging**: Training curves uploaded automatically

---

**祝训练顺利！/ Happy training!**

如有问题，请参考详细文档或联系项目维护者。

For questions, please refer to the detailed documentation or contact the project maintainer.

---

**最后更新 / Last updated**: 2025-10-23
