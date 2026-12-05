# Scaling CRL 无 BC 与 OGBench CRL+BC 深度实验

## 两组设置

两组共用任务 `antmaze-giant-navigate-v0`、公开训练与验证数据、种子 `0` 和评估口径。每个作业更新 100 万次，在第 1 次更新及之后每 10 万次评估。评估覆盖 5 个预设目标，每目标 50 局，报告各目标成功率的等权平均。两台 H100 节点各跑 5 个作业，每个作业独占一张卡。

| 项目 | Scaling CRL · 单 critic | OGBench CRL · 双 critic |
| --- | --- | --- |
| 网络深度 | 4/8/16/32/64 层，对应 1/2/4/8/16 个四层残差块；stem 与输出层在计数之外 | 原生 MLP 的 4/8/16/32/64 个隐藏层；输出层在计数之外 |
| Critic | 一对独立的状态–动作和目标编码器，负 L2 打分，InfoNCE 和 `0.1` 的 logsumexp 平方惩罚 | 两对独立编码器，双线性打分，原版对比二元交叉熵 |
| Actor | 状态依赖方差的 tanh Gaussian，优化 `α log π − Q`，独立学习熵温度，**无 BC 项** | 原版 DDPG+BC，使用 `min(Q₁,Q₂)`，BC 系数 `0.1` |
| 宽度 / 表征 / batch | `256 / 64 / 256` | `512 / 512 / 1024` |
| Adam 学习率 / 目标采样折扣 | `3e-4 / 0.99` | `3e-4 / 0.995` |

两条曲线对照的是两套算法设置。仅凭成功率差异无法归因于 critic 数量或 OOD 高估。Scaling CRL 的图 18 离线配置仍待确认。单种子曲线没有跨种子误差带。 [Scaling CRL 图 2 与附录 A.8](https://arxiv.org/html/2503.14858v5) · [OGBench 任务命令](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh#L132-L142)

## 相对 Scaling CRL 原仓库的差异

基准为 `wang-kevin3290/scaling-crl` 的 `17acb519ddc4325c8662b1f8c68ed6a5f31857fc`。训练适配在 `scaling_crl.py`。 [原训练代码](https://github.com/wang-kevin3290/scaling-crl/blob/17acb519ddc4325c8662b1f8c68ed6a5f31857fc/train.py) · [原采样代码](https://github.com/wang-kevin3290/scaling-crl/blob/17acb519ddc4325c8662b1f8c68ed6a5f31857fc/buffer.py#L128-L231)

- **环境和训练数据。** 原版通过 Brax/MJX 与 JaxGCRL 环境交互，预填并滚动更新 replay buffer。这里读取 OGBench 的固定 train/validation 文件，用 OGBench MuJoCo 环境做评估，训练阶段从固定数据均匀有放回抽取有效转移。移除了在线探索、采集、buffer 预填及每轮在线数据重采样。训练和评估都从 Ant 观测取前两维坐标作为目标，沿用原版 Ant 的切片口径。
- **Hindsight 采样。** 原版先从在线缓冲区截取 1,000 步窗口，再在其中同一轨迹内按 `0.99^Δt` 采未来目标，并给当前步 `1e-5` 的权重。这里在 OGBench 固定轨迹的可用后缀内按相同权重重新归一化，用 NumPy 逆 CDF 抽样。Actor 与 critic 共用同一个重标目标。窗口边界、样本顺序和 PRNG 分流跟原代码不同。
- **网络接入。** 以原版网络为依据重写 trainer 接口，合并了重复的残差骨干代码。Dense → LayerNorm → Swish、四层块、LeCun uniform、独立的 φ/ψ、actor 均值和 log-std 头及其 `[-5, 2]` 范围沿用原版。只改五档深度和参数树/初始化键的组织。原在线 checkpoint 格式与此处不同。
- **优化与预算。** 原版的 actor、critic、熵温度三个 Adam 更新均保留，学习率与网络及 loss 数值见上表。维持原版 actor/温度先于 critic 的更新顺序。熵温度初始 `log α=0`，目标熵是 `-0.5 × 动作维数`。作业从原版以在线环境步和 epoch 管理的预算改为 100 万次离线更新，种子从公共脚本默认 `1000` 改为两组统一的 `0`。移除了原在线训练专用开关，在 OGBench 接口下汇报标量损失、验证损失和实际的熵温度。
- **评估和运行。** 原版使用 Brax 并行评估；这里用 OGBench 五目标、每目标 50 局的口径和 `tanh(mean)` 评估，每 5,000 步记录训练指标，默认在 1M 保存 checkpoint。依赖改用本仓库固定的 Python 3.11/JAX/Flax/MuJoCo 组合，移除了 Brax 和在线训练入口。

## 相对 OGBench 原仓库的差异

基准为 `seohongpark/ogbench` 的 `6eda27402c69681cfe584cc9f3a3fe2a24ec9163`。`impls/agents/crl.py`、`impls/utils/networks.py`、数据集采样和成功率计算源码均直接沿用。 [原 CRL 源码](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/crl.py) · [原网络代码](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/utils/networks.py)

- **正式训练参数唯一变化是隐藏层数。** 启动参数将 actor 与两个 critic 的编码器从原来各 3 层宽 512 的 MLP 改为各 4、8、16、32、64 层，每层继续使用宽度 512，并沿用原网络各自的激活、归一化、初始化、输出头和分数计算。沿用该任务原启动命令的 `--agent.alpha=0.1 --agent.discount=0.995 --eval_episodes=50`。两套 Q、取最小值、目标采样、优化器、batch、训练步数、评估间隔、checkpoint 周期及 seed 默认值保持上游设置。
- **上游补丁只动三个文件。** `main.py` 增加单 critic learner 和数据采样器的入口分支，并显式为 Gymnasium 环境及动作空间设种子。`utils/env_utils.py` 支持通过 `OGBENCH_DATASET_DIR` 读取已缓存的数据。`utils/log_utils.py` 允许 `WANDB_MODE` 控制同步。双 critic 组只走 OGBench 原有 agent 分支。
- **两组共用的运行封装。** 固定 OGBench 提交与运行依赖。启动器绑定每个进程的 GPU、关闭视频和 W&B 同步，保存命令、CSV、日志、退出码和 checkpoint。汇总脚本从完成的十个作业生成两面板图和终点数据。`--smoke` 单独调整步数、batch 和评估规模用于检查连通性。

## 在联网的 Linux x86_64 机器准备

在仓库根目录，用与内网节点兼容的 Python 3.11 环境准备上游源码、CUDA 12 依赖和数据。`wheelhouse/` 含 GPU 依赖，体积较大。

```bash
bash scripts/prepare.sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip wheel --wheel-dir wheelhouse -r requirements.txt 'jax[cuda12]==0.4.38' ./.ogbench
python -m pip install --no-index --find-links wheelhouse -r requirements.txt ogbench==1.2.2
python -c 'from ogbench.utils import download_datasets; download_datasets(["antmaze-giant-navigate-v0"], "data")'
(cd data && sha256sum *.npz > SHA256SUMS)
```

复制仓库文件、已打补丁的 `.ogbench/`、`wheelhouse/` 和 `data/`。每台内网节点从仓库根目录创建自己的虚拟环境。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links wheelhouse -r requirements.txt 'jax[cuda12]==0.4.38' ogbench==1.2.2
(cd data && sha256sum -c SHA256SUMS)
JAX_PLATFORMS=cuda,cpu python -c 'import jax; print(jax.devices())'
```

公开下载的文件 SHA-256 记录如下。

```text
387791c414cfba2d77eda64a47f3b6db7950bdf146ae901e4f08c2c2f9e0f3aa  antmaze-giant-navigate-v0.npz
61d40e91899f496030fb4ee73ffd61c20dad502ab6cc8075744867097930ce71  antmaze-giant-navigate-v0-val.npz
```

## 两台 H100 各启动一组

```bash
# 节点 1
python run.py --critics 1 --gpus 0,1,2,3,4 --dataset-dir data

# 节点 2
python run.py --critics 2 --gpus 0,1,2,3,4 --dataset-dir data
```

可以先加 `--plan` 查看全部命令。在 H100 上做短跑时，将卡号改成 `--gpus 0`，并加上 `--smoke --depths 4`。短跑使用两次更新、batch 16 和单目标单回合评估，写入 `runs/smoke/`。正式作业写入 `runs/full/`。每个深度的目录内包含 `command.json`、`console.log`、退出状态、OGBench 的参数与评估 CSV，以及最终 checkpoint。失败后可以用 `--depths` 指定失败的深度，使用新的 `--output` 重跑这些作业。

将两台节点的 `runs/full/k*-d*` 目录合并到同一个结果目录。作图脚本会检查十个作业是否成功完成，且每个评估记录都到达 100 万次更新。

```bash
python plot_results.py runs/full
```

`success.png` 展示两组的深度曲线，`final_success.csv` 提供十个配置在 100 万次更新时的成功率。

## 已验证范围

两种 critic 已在 CPU 上使用正式数据文件各完成两次训练更新，均生成评估 CSV 和 checkpoint。测试覆盖全部五档的残差层数、单 critic 的张量形状和双 critic 的最小 Q 聚合。正式 H100 作业待在内网运行。
