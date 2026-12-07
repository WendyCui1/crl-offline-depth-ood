# LAC 与 Scale CRL 的 4 层、64 层对照

全部设置使用 OGBench `antmaze-giant-navigate-v0` 的同一份离线导航数据，固定 seed 0。每个新策略训练 20 万次梯度更新，在 10 万、20 万步各评估每任务 50 局。每档深度报告五个任务的平均成功率。4 层和 64 层分别指每个被加深的残差栈包含 1 个和 16 个四层残差块。

| 方法 | 4 / 64 层加在哪里 | 任务组织 | 新训练作业 |
| --- | --- | --- | ---: |
| Scale CRL 基线 | 原 OGBench 双 critic 的状态–动作、目标编码器和 actor | 每档一个目标条件策略 | 0 |
| LAC-L | LAC 的单 critic，actor 固定为 4 层宽 512 的普通 MLP | 每档五个独立单目标策略 | 10 |
| Scale CRL + LAC | Scale CRL 单 critic 的两个编码器，actor 固定使用 LAC-L 的 4 层宽 512 MLP | 每档一个目标条件策略 | 2 |

基线复用已完成的 OGBench K=2 深度实验。4 层在 10 万、20 万步的成功率分别为 26.4%、35.6%，64 层为 0.4%、0.0%。基线使用 OGBench 的 CRL 对比损失和 DDPG+BC。它来自本仓库已完成的深度实验。 [基线设置](04-ogbench-crl-200k.md)

## 与原作者代码的差异

纯 LAC 直接调用作者的 learner、actor、critic 和序列采样器。按论文附录表 5 的 AntMaze 配置，使用 Adam 学习率 3e-4、batch 256、折扣 0.995、BC 系数 10、4 步目标、Polyak 0.005、1 个 critic、51 个原子，支持区间为 [-200, 0]。作者 README 的 `alpha` 在当前代码中叫 `lmbda`。分布支持区间采用论文的 `[-1/(1-γ), 0]` 公式。作者代码将动作 clip 到 [-1, 1]，表 5 列的是 tanh，本实验保留代码行为。每档 critic 宽度 256，保留原代码残差栈的 bfloat16 计算和 float32 参数。论文默认 32 层、100 万步，本轮按要求改为 4/64 层、20 万步，使用本仓库的训练、评估、日志和多卡入口。 [LAC 论文表 5](https://arxiv.org/html/2608.26659#S6.T5) · [固定的 LAC 源码](https://github.com/9hyeon1225/LAC/tree/a2c9039d4f925963fab987b0602222709a6a6462)

迁移组用 LAC-L 的确定性 actor，输入为状态和目标的拼接，两档都固定 4 个宽 512 的隐藏层。单 critic 复用已跑基线的宽 512 残差骨干，状态–动作和目标两路编码器各加入 4 或 64 层残差。两路特征逐元素相乘并按维度缩放，再映射为 51 个原子的分布。此组使用同一套 LAC 优化器、4 步目标、C51 交叉熵、目标网络和 MSE 行为克隆。该组使用 OGBench 单任务奖励重标记，对每个训练样本均匀选择一个预设任务，以对应的固定目标观测拼接当前状态和后继状态。纯 LAC 不输入目标，每个任务保持原始单任务奖励。两组在同一组固定目标上评估，使用相同的每局种子。

源码补丁增加了网络工厂的可选参数，纯 LAC 沿用默认工厂。兼容补丁跳过现有 JAX/Flax 依赖不支持的扫描广播检查，原残差栈的参数、计算和梯度路径保持原样。

基线评估使用原目标条件环境，LAC 两组使用 OGBench 固定目标的单任务环境。两套环境的目标扰动和成功判定时点可能不同。纯 LAC 每个目标都有 20 万次参数更新，迁移组用同一个 20 万步策略覆盖五个目标。比较时先看各方法自己的 `64 层 − 4 层` 成功率差，再看迁移组能否缩小基线的深度差。这个对照同时改变价值目标、actor 损失和奖励重标记，成功率变化本身无法辨别 OOD 动作高估的作用。

## 内网启动

在仓库根目录运行。已有 OGBench 虚拟环境可以直接使用。首次准备会取固定版本的 LAC 和 OGBench 源码，请在能连 GitHub 的机器运行 `prepare_lac.sh`，或把准备后的 `.lac/` 和 `.ogbench-200k/` 随实验工作目录拷入内网。数据放在 `data/antmaze-giant-navigate-v0.npz`。已缓存原始数据时，两组使用同一个文件，无需再下载五份数据。

```bash
source .venv/bin/activate
bash scripts/prepare_lac.sh
export JAX_PLATFORMS=cuda,cpu
```

如果还没有数据，在启动并行作业前下载一次。

```bash
PYTHONPATH=.ogbench-200k python -c 'import ogbench; ogbench.download_datasets(["antmaze-giant-navigate-v0"], "data")'
```

### 纯 LAC-L

同一档深度的五个任务可分配给五张 H100。先准备好数据，再把整段交给 Bash 执行。

```bash
bash <<'BASH'
set -eu
mkdir -p runs/lac-200k/logs
for depth in 4 64; do
  pids=()
  for task in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$((task - 1)) python lac_experiment.py train \
      --method lac --depth "$depth" --task "$task" \
      > "runs/lac-200k/logs/lac-d${depth}-task${task}.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  if [[ "$failed" -ne 0 ]]; then
    exit 1
  fi
done
BASH
```

### Scale CRL + LAC

只加深 critic 的迁移组写入 `scale-lac-critic-d4` 和 `scale-lac-critic-d64`，汇总读取这两个目录。此前 actor 与 critic 一起加深的作业使用旧路径。

先用 8 张 H100 测 64 层，再按实测速率选择同机设备数。测速固定全局 batch 256，预热 50 步后测 2,000 步。增加卡数时全局 batch 仍为 256。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python lac_experiment.py train \
  --method scale-lac --depth 64 --devices 8 --benchmark-updates 2000

cat runs/lac-200k/benchmark-8devices/scale-lac-critic-d64/shared/throughput.json
```

用 `first_update_seconds + remaining_warmup_seconds + 199950 / updates_per_second` 估算 20 万步训练。正式作业还包括数据加载、两次 checkpoint 保存和两次 CPU 评估，每次共 250 局。对比单卡时将可见设备设为 `0` 并传 `--devices 1`。可以用同样的测速参数测纯 LAC，只需改用 `--method lac --task 1`。

```bash
for depth in 4 64; do
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python lac_experiment.py train \
    --method scale-lac --depth "$depth" --devices 8 || exit $?
done
```

### 汇总三个方法

在内网用已有基线数据创建 `depth,step,success` 三列的 CSV，成功率按 0 到 1 填写。汇总脚本要求两种新方法各深度、各评估步都完成五项任务。

```bash
mkdir -p runs/lac-200k
cat > runs/lac-200k/scale-crl-reference.csv <<'CSV'
depth,step,success
4,100000,0.264
4,200000,0.356
64,100000,0.004
64,200000,0.000
CSV

python lac_experiment.py compare --reference-csv runs/lac-200k/scale-crl-reference.csv
```

每个作业输出 `config.json`、`params_<step>.pkl`、`eval.csv`。64 层迁移组的完整 checkpoint 约 830 MiB，包含优化器状态和目标网络。汇总结果是 `runs/lac-200k/depth_comparison.csv`，包含两档成功率及深层减浅层的百分点差。正式作业不会覆盖已有目录，可以用 `--results-dir` 指定另一轮输出位置。
