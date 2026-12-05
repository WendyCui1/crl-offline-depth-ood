# OGBench 原生 CRL 基线与残差深度 · 20 万步

## 论文与官方设置

OGBench Table 2 给 `antmaze-giant-navigate-v0` 的 CRL 报告 **16% ± 3%**。论文 §8.2 和附录 E.4 的正式口径是 8 个种子，各训练 100 万次更新，每 10 万步评估 5 个目标、每目标 50 局。先对每个种子的 80、90、100 万步结果取平均，再报告跨种子均值与标准差。本实验使用一个种子 `0`、20 万步，报告早期学习曲线和 20 万步成功率。16% ± 3% 是完整预算的论文参考值。 [OGBench §8 与附录 E.4](https://arxiv.org/html/2410.20092)

两组均使用 OGBench 官方代码 `6eda27402c69681cfe584cc9f3a3fe2a24ec9163`。以 `impls/hyperparameters.sh` 的该任务 CRL 命令为准，结合附录 D、E 和 `agents/crl.py` 的默认设置。

| 项目 | 两组共用设置 |
| --- | --- |
| 任务与数据 | `antmaze-giant-navigate-v0`，原版 train/validation NPZ，29 维完整状态与目标观测，8 维连续动作 |
| Critic | 两个独立的双线性 critic，状态–动作和目标编码器各输出 512 维，使用对比二元交叉熵 |
| 策略提取 | DDPG+BC，取较小的 critic 分数并按 batch 的绝对均值归一化，BC 系数 `0.1`，actor 使用固定单位标准差 |
| 网络与优化 | 原版三层 512 宽 GELU MLP，原 MLP 的 critic 层带 LayerNorm，actor 层沿用原版设置。Adam `3e-4`，batch `1024`，折扣 `0.995` |
| 目标采样 | critic 的正样本取同轨迹几何采样的未来目标，actor 取同轨迹均匀采样的未来目标，其他 batch 目标作 critic 的负样本 |
| 评估 | 用确定性均值策略评估原版 5 个目标，每目标 50 局，记录第 1、10 万、20 万次更新的逐目标和整体成功率 |

来源包括官方任务命令、CRL 模块和评估默认参数。 [任务命令](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh#L132-L142) · [CRL 实现](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/crl.py) · [官方训练入口](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/main.py)

## 实验 1 · 原版基线

直接走 `main.py --agent=agents/crl.py` 的原生三层 MLP 和损失。运行封装将训练预算与最终 checkpoint 降到 20 万次更新，设种子 `0`，指定缓存路径，关闭 W&B 同步和额外视频回合。默认的单卡作业调用原版更新与评估逻辑。

## 实验 2 · 原版 MLP 加残差块

在 actor 和两个 critic 各自的状态–动作与目标编码器中，保留原来三层 MLP 和输出投影。将残差块插在第三个隐藏层之后、输出投影之前。每块含四组 512 宽 Dense → LayerNorm → Swish，块输出加回块输入。深度 `4/16/64` 分别表示每个网络**新增** `1/4/16` 个块，也就是在原有三层上新增 `4/16/64` 个隐藏层。原版各层保持相同的初始化。 [Scaling CRL 图 2](https://arxiv.org/html/2503.14858v5#S3.F2)

实验 2 相对实验 1 的唯一模型开关是 `--agent.residual_depth`。双 critic 聚合、BC、采样、表示维度、数据和优化设置均沿用实验 1。第 20 万步的深度比较只涉及这个固定种子的结果。

## 在内网 H100 上运行

已有上一轮的 Python 环境和数据时可直接复用。`prepare.sh --ogbench` 从固定上游提交导出 `.ogbench-200k/`。若内网已有 `.ogbench/.git`，导出过程无需联网。可在联网机器完成准备并把 `.ogbench-200k/` 一并复制到内网。首次安装依赖与缓存数据见 [离线环境准备](02-critic-count-depth.md#在联网的-linux-x86_64-机器准备)。

```bash
bash scripts/prepare.sh --ogbench

# 实验 1，仅原版基线
python run.py --ogbench --gpus 0 --dataset-dir data
python plot_results.py runs/ogbench-200k --ogbench --depths 0

# 实验 2，仅三档残差深度
python run.py --ogbench --depths 4 16 64 --gpus 1,2,3 --dataset-dir data

python plot_results.py runs/ogbench-200k --ogbench
```

默认只跑原版基线，可以先检查它在 10 万和 20 万步的成功率。余下的残差档位可用 `--depths` 按需选择，例如先跑 `--depths 4 16 --gpus 1,2`，再单独启动 64 层。每个作业独占一张卡。`--plan` 打印实际命令。`--smoke --depths 0 --gpus 0` 可以先检查安装和数据路径，使用两次更新、batch 16 和一次评估回合，单独保存到 `runs/ogbench-smoke/`。

正式输出目录中的 `k2-d0/` 是基线，`k2-d4/`、`k2-d16/`、`k2-d64/` 是残差组。每组保存实际配置、训练和评估 CSV 及 `params_200000.pkl`。汇总生成 `success.png` 和 `final_success.csv`。

## 在同一台机器上加速单个 64 层作业

更新仓库后重跑 `bash scripts/prepare.sh --ogbench`。已有 `.ogbench-200k/` 的节点可以在内网直接应用新增补丁。`--devices-per-job` 让选定的 GPU 训练同一个模型。每张卡复制模型和 Adam 状态，分到全局 batch 1024 的一部分。原有对比损失仍在同一批 1024 个样本上配对，actor 的 Q 归一化仍用整个 batch。JAX 在分片计算中处理所需的跨卡通信。 [JAX JIT 分片说明](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html)

先顺序测速，避免其他作业干扰。以下三个作业各预热 50 次，之后同步计时 2,000 次；保持正式模型和 batch，跳过评估及 checkpoint 保存。

```bash
python run.py --ogbench --depths 64 --gpus 0 --benchmark-updates 2000 --dataset-dir data
python run.py --ogbench --depths 64 --gpus 0,1 --devices-per-job 2 --benchmark-updates 2000 --dataset-dir data
python run.py --ogbench --depths 64 --gpus 0,1,2,3 --devices-per-job 4 --benchmark-updates 2000 --dataset-dir data
```

`runs/ogbench-benchmark-*gpu/` 内的 `throughput.json` 记录实际设备、首次更新（含编译）时间和预热后的 `updates_per_second`。如果 4 卡仍有明显收益，可再用 `--gpus 0,1,2,3,4,5,6,7 --devices-per-job 8` 测速。用 `200000 ÷ updates_per_second` 估算正式训练时间，再加首次编译和 CPU 评估的时间。

若测速显示 4 卡合适，正式训练使用以下命令。`--devices-per-job 4` 会把卡号 `0,1,2,3` 交给一个 64 层作业。正式作业仍在 20 万步保存可单卡读取的 checkpoint。

```bash
python run.py --ogbench --depths 64 --gpus 0,1,2,3 --devices-per-job 4 --dataset-dir data
```
