import wandb

# 初始化API
api = wandb.Api()

# 替换为你的Sweep路径（格式：用户名/项目名/sweep_id）
sweep_path = " AdaShampoo/simplevit_cifar10/5s5050kv"
sweep = api.sweep(sweep_path)
runs = sweep.runs
metric_name = "val_epoch_acc"
# 按验证准确率最高选择最佳运行（根据需求调整指标）
best_metric = None
best_config = None

for run in runs:
    if run.state == "finished":  # 确保运行已完成
        metric = run.summary.get(metric_name)  # 替换为你的指标名称，如"val_loss"
        if metric is not None:
            if (best_metric is None) or (metric > best_metric):  # 如果是loss则改为 metric < best_metric
                best_metric = metric
                best_config = run.config

print("Best Config:", best_config)
print(f'Best {metric_name}', best_metric)