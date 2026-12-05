# 初步实验 1 · OGBench `antmaze-giant-navigate-v0`

## 论文目标

| 项目 | 图 18 左图 |
| --- | --- |
| 基准 | OGBench |
| 任务 | `antmaze-giant-navigate-v0` |
| 算法 | 论文的离线 CRL |
| 网络深度 | 4、8、16、32、64 |
| 横轴 | 论文标为 `Env Steps`，图示范围 0–1,000,000。计数定义待原配置确认 |
| 纵轴 | `Success`，阴影汇总方式待作者确认 |

论文图中，深度 4 在训练后半段的成功率高于其余深度。复现应从各深度实际运行的逐种子评估日志生成曲线，并使用作者的步数口径、评估设置和阴影汇总方法。 [论文 §4.6 与附录 A.8](https://arxiv.org/html/2503.14858v5)

## 已核查的上游代码

项目主页指向 `wang-kevin3290/scaling-crl`。核查时 `main` 指向 `17acb519ddc4325c8662b1f8c68ed6a5f31857fc`，同时检查了公开分支和发布记录，未找到可归属于图 18 左图的离线入口或启动配置。 [作者项目主页](https://wang-kevin3290.github.io/scaling-crl/) · [核查的提交](https://github.com/wang-kevin3290/scaling-crl/tree/17acb519ddc4325c8662b1f8c68ed6a5f31857fc)

- 公开 `train.py` 的训练循环调用 `get_experience`，将当前策略与环境交互产生的轨迹写入回放缓冲区，再抽样更新。`wandb_mode='offline'` 控制日志记录。 [采样与写入](https://github.com/wang-kevin3290/scaling-crl/blob/17acb519ddc4325c8662b1f8c68ed6a5f31857fc/train.py#L685-L710) · [训练步骤](https://github.com/wang-kevin3290/scaling-crl/blob/17acb519ddc4325c8662b1f8c68ed6a5f31857fc/train.py#L849-L868) · [日志配置](https://github.com/wang-kevin3290/scaling-crl/blob/17acb519ddc4325c8662b1f8c68ed6a5f31857fc/train.py#L29-L37)
- `results_data/` 包含图 1、7、12 的 JSON。没有找到图 18 的逐种子评估日志。 [结果目录](https://github.com/wang-kevin3290/scaling-crl/tree/17acb519ddc4325c8662b1f8c68ed6a5f31857fc/results_data)
- OGBench 提供自己的 CRL 参考实现。它与论文图 18 的代码和配置的对应关系尚未确认。 [OGBench 参考实现](https://github.com/seohongpark/ogbench#running-the-reference-implementations)

## 启动所需资料

需要作者用于图 18 左图的离线源码或可定位到提交的代码地址，以及可解析出五个深度和全部种子的启动命令或配置。还需从这些资料核实 OGBench 版本、数据文件和切分、依赖版本、网络深度的实现口径、训练步数计数规则、评估目标与回合数、评估间隔和跨种子统计方法。

拿到资料后，记录源码提交、数据校验值和实际生效的配置，按原命令训练五个深度，保留各个种子的评估日志，再用作者的汇总方式生成单图。当前状态为**未启动训练，未生成复现曲线**。
