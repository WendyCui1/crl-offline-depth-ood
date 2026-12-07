# OGBench 残差深度与 critic 数量对照

## 训练设置

在 `antmaze-giant-navigate-v0` 上比较 **K=2 和 K=5**，每组包含新增残差深度 4、16、64。维持上轮 `seed=0`、每作业 20 万次梯度更新、全局 batch 1024，并在第 1、10 万、20 万步按 5 个目标、每目标 50 局评估。每个 critic 有独立的状态–动作和目标编码器，训练损失仍按所有 critic 平均。Actor 使用所有 critic 的最小分数，保留 OGBench 的全局 Q 归一化和 BC 系数 `0.1`。 [上轮完整设置](04-ogbench-crl-200k.md) · [OGBench CRL 原实现](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/crl.py)

每个深度比较 K=5 相对 K=2 的成功率变化，再看 16 层、64 层相对 4 层的落后幅度是否缩小。查看深层的绝对成功率，避免把浅层退步造成的差距缩小当成深层改善。参考结果来自同一个训练种子，评估回合没有按回合 ID 配对。

## 复用 K=2，只训练三档 K=5

准备和训练命令如下。已有 `.ogbench-200k/` 的节点上，准备脚本可直接应用新补丁。两条训练命令可以在不同终端运行，GPU 分组互不重叠。

```bash
bash scripts/prepare.sh --ogbench
python run.py --ogbench --critics 5 --depths 4 16 --gpus 0,1 --dataset-dir data
python run.py --ogbench --critics 5 --depths 64 --gpus 2,3,4,5 --devices-per-job 4 --dataset-dir data
```

64 层继续使用多卡入口。若已有该配置的测速最佳卡数，按实际结果调整 `--gpus` 和 `--devices-per-job`。要在 8 张卡上短测 K=5 的 64 层，可使用下面的命令。

```bash
python run.py --ogbench --critics 5 --depths 64 --gpus 0,1,2,3,4,5,6,7 \
  --devices-per-job 8 --benchmark-updates 2000 --dataset-dir data
```

如需重跑 K=2，用 `--critics 2 --depths 4 16 64` 和新的 `--output`，保留上轮结果。

## 成功率与深度差距

若两组作业都在 `runs/ogbench-200k/`，可以直接汇总。若 K=2 作业在别处，通过 `--reference-results` 指定其根目录。

```bash
python plot_results.py runs/ogbench-200k --ogbench --compare-critics
```

如果 K=2 某档作业在 checkpoint 保存后由 CPU 补评，可用 `--reference-csv` 提供已确认的 10 万与 20 万步结果。CSV 包含 `depth,step,success` 三列，`success` 使用 0 到 1 的比例。汇总输出 `critic_comparison.png` 和 `critic_comparison.csv`，包含每档 K=5 对 K=2 的成功率变化，以及相对最浅深度的差距缩小量，均以百分点表示。

```bash
python plot_results.py runs/ogbench-200k --ogbench --compare-critics --reference-csv path/to/k2-results.csv
```

## 用已有 checkpoint 检查动作高估

将两组 20 万步 checkpoint 和对应的 `flags.json` 放在原作业目录内。默认选 64 个验证集状态，用同一深度的 K=2 actor 给出候选动作，从近邻数据找高支持动作。两种动作在同一个 MuJoCo 状态分别执行一次，随后使用固定的 K=2、4 层 actor（温度 `0.3`），配对重复 3 次，最多 100 步。每个深度的两种 critic 都对**相同的候选动作与实际 rollout**打分，以免将候选策略变化混进 critic 排序对比。

```bash
JAX_PLATFORMS=cpu python diagnose_ood.py runs/ogbench-200k --ogbench --dataset-dir data
```

K=2 checkpoint 在另一个根目录时，可使用 `--reference-results`。`critic_ood_pairs.csv` 保存逐状态分数、数据支持度、实测到达率和排序反转。`critic_ood_summary.json` 汇总低支持动作被赋予更高分、实际到达率却更低的比例。深层成功率回升且这种排序反转减少，会为 OOD 高估假设提供更直接的证据。仅改善成功率还不足以把原因归结为 OOD 高估。
