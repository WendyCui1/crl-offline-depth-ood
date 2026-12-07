# CRL 离线深度扩展与 OOD 动作高估

**研究假设**：在固定数据集上训练的对比强化学习（CRL）中，critic 可能高估数据分布外（OOD）动作的价值。Actor 因此可能偏向这些动作，抵消加深网络本可带来的性能收益。

## 当前实验 · OGBench 原生 CRL

在 `antmaze-giant-navigate-v0` 上，用种子 `0` 比较 OGBench 原版 MLP 与加入 4、16、64 层 Scaling CRL 残差块的版本。四个作业各训练 20 万次梯度更新，保留原版双 critic 与 DDPG+BC。 [设置核对与运行说明](experiments/04-ogbench-crl-200k.md)

64 层作业支持用同一台机器的多张 GPU 训练，并可先做短时间吞吐比较。 [多卡运行与测速](experiments/04-ogbench-crl-200k.md#在同一台机器上加速单个-64-层作业)

在同一套 OGBench 设置上，新增 4、16、64 层均可比较 2 与 5 个 critic。可以复用已完成的 K=2 结果，并用保存的 checkpoint 检查两组对低支持动作的排序差异。 [Critic 数量对照](experiments/05-ogbench-critic-count.md)

## LAC 与 Scale CRL 深度对照

在同一 AntMaze 数据上比较已有 Scale CRL 基线、纯 LAC-L 和 Scale CRL + LAC，均取 4 与 64 层残差深度。两组新实验各策略训练 20 万步，支持同机多卡测速和按五个任务汇总。 [设置、内网命令和结果汇总](experiments/06-lac-depth.md)

## 初步实验 1 · 复现图 18 左图

在 OGBench 的 `antmaze-giant-navigate-v0` 上，使用 Wang 等人生成图 18 的原始离线 CRL 代码和配置，比较深度 **4、8、16、32、64** 在图示 **0–100 万步**内的成功率。每个深度沿用作者对应的配置和种子，不调整超参数。复现基线用于确认深度与成功率的关系。检验 OOD 假设还需要测量动作价值高估，并观察抑制高估后深层与浅层模型的成功率差距是否缩小。 [论文附录 A.8](https://arxiv.org/html/2503.14858v5)

作者用于图 18 的离线训练入口和配置仍待确认。 [复现记录](experiments/01-figure-18-left.md)

## 两篇论文的离线深度实验

在 `antmaze-giant-navigate-v0` 上，用种子 **0** 跑两组各五档深度，共 **10 个**独立作业。Scaling CRL 组使用作者的四层残差块、单 critic、InfoNCE 和带熵项的 actor 更新，BC 项为零。OGBench 组使用原生 MLP、两个 critic、对比二元交叉熵和 DDPG+BC，actor 取 `min(Q₁, Q₂)`。

两台 H100 节点可以各跑一组，每档深度用一张卡。两组相对上游的差异、内网安装和运行命令见 [实验说明](experiments/02-critic-count-depth.md)。

此前的 [4 层与 64 层短跑](experiments/03-depth-pilot.md) 使用 Scaling CRL 无 BC 版本，两组 checkpoint 可用于配对评估 OOD 动作。

## 已有线索 · D4RL 迷宫轨迹

在 `antmaze-large-play-v2` 上，CRL+BC 的 K=2 和 K=5 在 75,000 步配对，K=2 另保留 150,000 步的论文终点。只给终点时，两组均为 0/20 成功，附图所示的 K=5 轨迹走得更远。提供中间航点时，K=2 为 3/20，K=5 为 4/20。这些轨迹为研究提供线索，评估没有直接测量 OOD 动作的价值误差。 [已有实验仓库](https://github.com/WendyCui1/antmaze-critic-count)
