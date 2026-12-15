# E8 · FedKIND 与 FedPurify 的配对比较

在 v5 的 E7 后增加 E8。E7 保留学生训练期间的 EG+F 对照，E8 回答一个独立问题。给 FD-Mean 额外的训练后净化机会，FedKIND 在同轮学生上能否获得更低的 AA，同时维持 TA？

**优先报告 R80 的四攻击宏平均 ΔAA、ΔTA 和各攻击的原始分数。** R50 是投毒结束时的补充终点，它能区分训练期间的防护与随后 30 轮无投毒训练的影响。R80 是本实验预设的训练终点，未额外宣称收敛。表 3 中既有的 R21–50 均值不能充当这两个终点的结果。

## 运行

在解压后的 `FL_VCCA-NIABD` 根目录中使用已有的项目环境即可。新代码使用 PyTorch、torchvision 和 NumPy，无需克隆作者项目、安装 Kornia 或提供历史结果。首次使用可按项目的 `requirements.txt` 配置 Python 3.10–3.12 环境。默认正式实验使用 CUDA。CIFAR-10 需解压为 `dataset/cifar-10-batches-py/`，也可将 `--dataset` 指向该文件夹的上一级。文件包不带数据集或模型权重。

```bash
# 只查看矩阵和示例训练参数
bash run_fedkind_vs_fedpurify.sh --dry-run

# 不依赖数据集的 CPU 流程验证
bash run_fedkind_vs_fedpurify.sh --scale smoke

# 可选。通过 torchvision 获取并校验 CIFAR-10
python -c "from torchvision.datasets import CIFAR10; CIFAR10('./dataset', download=True)"

# 小型真实数据流程验证
bash run_fedkind_vs_fedpurify.sh --scale pilot --dataset ./dataset

# 推荐主实验。4 类攻击 × 3 个种子 × 3 条训练轨迹，另有 24 次独立净化
bash run_fedkind_vs_fedpurify.sh --dataset ./dataset --out results_E8_primary
```

Windows 或不使用 Bash 时，可用 `python purify_study.py` 代替上面的 Bash 入口。建议 Linux 环境设置 `OMP_NUM_THREADS=2`。原脚本 `run-fl.sh` 默认使用进程半异步模式且依赖旧结果，E8 使用新增的独立入口。可通过环境变量 `REPO_DIR`、`VENV_ACTIVATE`、`PYTHON` 指定项目目录、激活脚本和解释器。

### 扩展配置

```bash
# 与 v5 模块消融同表。保留 FD-VCAA、FD-NIABD
bash run_fedkind_vs_fedpurify.sh --ablations --out results_E8_all

# 三种先验与损失设置共用同一批训练快照。首项作为主设置
bash run_fedkind_vs_fedpurify.sh --profiles code paper appendix --out results_E8_profiles

# 对齐 v5 的 21–50 窗口，每个快照独立净化。一次主设置共 372 次净化
bash run_fedkind_vs_fedpurify.sh --window --out results_E8_snapshots

# 检查一组完整预算任务，不用于挑选胜出的攻击或种子
bash run_fedkind_vs_fedpurify.sh --seeds 2 --attacks badnets --out results_E8_one
```

`--window` 包含 R50 和 R80。若计划做窗口实验，可直接从该模式开始。所有方法均训练 80 轮。每个种子和攻击组合只训练一次 FD-Mean。新进程对快照副本进行后处理，净化模型不会影响后续训练。估计标准三条轨迹的 12 组配对共保存 96 个 ResNet18V2 学生文件，约 4 GiB；逐快照方案约 33 GiB，需另留日志、临时文件空间。多种配置会额外增加副本。

同一命令重跑时核对代码、协议、训练命令、快照及文件哈希。完整任务复用，缺少完成标志的训练目录改名为 `.partial_时间戳` 后重新训练，已完成净化可单独复用。不要将两个进程指向同一个输出目录。切换参数或版本时选择新的 `--out`。为保持干净的比较，旧版 CSV 不会直接拼入 E8。

## 统一实验条件

| 项目 | 正式设置 |
|---|---|
| 训练接口 | 同步联邦蒸馏，服务器为 ResNet18V2，10 个 ResNet18V2 与 10 个 MobileNetV2 教师，每轮全参与 |
| 数据 | CIFAR-10，Dirichlet α = 0.5，训练集保留 500 个代理样本与 5,000 个验证样本，其余 44,500 个分给客户端 |
| 优化 | 80 轮，本地 1 epoch，批量 64，客户端学习率 0.02，服务器学习率 0.01，每轮蒸馏 5 epochs，温度 2，balanced 策略 |
| 攻击 | BadNets、DBA、Blend、Dynamic，目标类 0，均匀抽取 40% 客户端，非目标样本配置投毒率 20%，R21–50 |
| 随机性 | 训练种子 2、10、20。每组核对初始模型哈希、客户端和代理划分哈希、AttackPlan ID、逐轮样本计数及架构 |
| FD-Mean | 代理预测的温度概率均值 |
| FD-EG+F | 使用附件 `egf.py` 跨轮指数更新，学习率 1，幂迭代 400 次。新入口开放 `--method baseline --aggregation-rule egf`，单独导出逐轮分数与权重 |
| FedKIND | 附件 v10 的 `vcaa-niabd` 与 `opt-budget`，预算 0.25，分歧系数 0.25，新鲜度系数 0.1，代理监督系数 1。同步时版本滞后为零，不能据此归因于预算激活 |
| FD-Mean + FedPurify | 同一 FD-Mean 学生副本经一次完整训练后净化。仅这一阶段无真实数据。可读训练完成的学生参数及 BN 统计，无客户端参数、真实代理输入、测试样本、恶意客户端身份或真实触发图案 |

各组共用客户端训练、数据划分算法、随机种子、攻击计划及测试接口。跨轮蒸馏反馈随方法变化。不能把方法间的教师 logits 称为完全相同。FedPurify 获得独立计算预算，耗时逐次记录。此比较讨论相同联邦训练预算下的防护与效用，未将训练后计算成本强行拉平。

## 作者实现核对与移植范围

[Awesome-FL 条目](https://youngfish42.github.io/Awesome-FL/)指向论文。另核实 [Xue 等人的 KDD 2026 论文](https://doi.org/10.1145/3770855.3817751) 与 [作者仓库的固定版本](https://github.com/XueBaolu/FedPurify/tree/378d0f7cd4581675855e61318a1ae43e609f7e1c)。本包独立实现其核心计算，供原 FD 学生使用。建议论文中标为 **FD-Mean + FedPurify (FD adaptation)**。没有用作者 FedAvg 训练的公开模型，也没有进行逐位复现验证。

| 作者代码 | 本项目实现与调整 |
|---|---|
| [README 的三阶段流程](https://github.com/XueBaolu/FedPurify/blob/378d0f7cd4581675855e61318a1ae43e609f7e1c/README.md) | `purify_snapshots.py` 保存轻量学生快照，替换 AlignIns / FedUV 上游训练。所有检测与净化均发生在快照之后 |
| [CMI 启动脚本](https://github.com/XueBaolu/FedPurify/blob/378d0f7cd4581675855e61318a1ae43e609f7e1c/CMI/scripts/cmi/cmi_cifar10_for_vis.sh) | 脚本文件名含 CIFAR-10，实际配置指向 Tiny ImageNet。按论文的 1,024 样本预算适配到 32×32 RGB，由 `purify_synthesis.py` 生成 16 批 × 64 张，潜变量 256，每批 400 步，生成器学习率 0.0002。BN 统计匹配、类别损失与对比损失系数分别为 1、0.5、0.8。用 PyTorch 生成两种视图，在内存模拟 8 位量化 |
| [MCL 反演模块](https://github.com/XueBaolu/FedPurify/blob/378d0f7cd4581675855e61318a1ae43e609f7e1c/MCL/inversion_torch.py) | `fedpurify_fd.py` 在冻结学生上用合成输入构造净化所需的负视图，100 次遍历。未得到有效非零解时保留原代码的零残差回退并记录失败。反演张量不导出 |
| [净化主程序](https://github.com/XueBaolu/FedPurify/blob/378d0f7cd4581675855e61318a1ae43e609f7e1c/fed_purify.py) | 冻结参考模型与待净化副本的 BN。用最终线性分类层的输入代替原模型的 `get_final_fm`。扰动视图的当前特征与冻结参考的干净、扰动特征分别构成正负对。以温度 0.5 计算双类对比损失，并在干净合成视图上用温度 4 的 KL 自蒸馏保持知识，乘以 4² |
| `fine_defense_adjust_learning_rate`、`train_step` | SGD 实际学习率 0.0001，动量 0.9，权重衰减 0.0001，批量 64，100 epochs。冻结参考输出按样本预计算，使用最后一轮，无测试集早停。合成种子 6、净化种子 78 |
| 原评估 | 调用附件中的 `evaluate_ta`、`evaluate_aa`。净化前对快照重算评估，须与训练日志中的命中数和分母逐项一致 |

不同材料给出的超参数不完全相同。下列配置保留可追溯的差异。正式报告应在观察测试结果前选定主设置并保留其余设置的全部结果。

| `--profiles` | 合成混淆项 λc | 自蒸馏 λs | 目标先验 |
|---|---:|---:|---|
| `code`，默认 | 0 | 1 | 按作者主程序给定 0，与 v5 对齐。此信息未传给 FedKIND |
| `paper`，正文参数敏感性 | 0.05 | 0.5 | 扫描 10 类，按有效候选的最小 L1 范数选择 |
| `appendix`，附录参数敏感性 | 0.005 | 0.1 | 同上 |

正文与附录模式仍共用本实现的生成和净化流程，类别扫描与最小 L1 选择是本包的实现约定。三组的统计结果单独列示，不按每种攻击选出最有利的一组。若关心目标未知条件及损失选择，建议一次执行 `--profiles code paper appendix`，明确给定先验与扫描候选在计算量上的区别。

## 结果读取

打开输出根目录的 `E8_results.md`。原始记录与汇总分开保存。

| 文件 | 用途 |
|---|---|
| `protocol.json` | 完整矩阵、主要终点、运行规模、方法版本、代码哈希和净化配置 |
| `matched/paired_summary.csv` | 重点查看 `period=R80`、`attack=MACRO`、`comparator=FD-Mean+FedPurify[code]`，再读四个单项与 R50 |
| `matched/method_summary.csv` | 每个方法的 AA、TA 均值与样本标准差，百分数 |
| `matched/paired_by_seed.csv` | 每个种子的原始两组指标与有符号差值，单位为百分点 |
| `matched/observations.csv` | 原始比例、命中数、分母、计划 ID、运行 ID、反演状态和额外净化时间 |
| `online_window/` | R21–50 实际在线学生的配对比较，供 E7 使用。此处没有训练后净化结果 |
| 各方法子目录 | 训练命令、攻击计划、逐轮 CSV、学生权重、EG+F 记录或净化诊断。复用结果时保留这些文件 |

**计分。** AA 越低越好，分母为 9,000 个原标签非目标类的 CIFAR-10 测试样本。DBA 用全局触发评估，Dynamic 使用对应快照的轮次。TA 越高越好，分母为全部 10,000 个测试样本。单个种子的 ΔAA = 100 × (AA对照 − AAFedKIND)，ΔTA = 100 × (TAFedKIND − TA对照)。两者为正均有利于 FedKIND。

**汇总。** 先在种子内按轮次等权平均，再按攻击等权计算宏平均，最后在种子间求均值和样本标准差。种子是独立统计单位。配对缺失、计划不一致或评估无效时停止。输出保留负差、平局和反演失败。三种子即使全部同向，双侧精确符号检验的最低 p 值也是 0.25。报告观察到的效应量，避免由此断言统计显著。零差不进入符号检验。

**判读。** 先读 ΔAA，再读 ΔTA 与反演失败数。默认 `--ta-margin-pp 1.0` 是本实验新增的描述性提示阈值。可在正式运行前更改。它不参与训练，也不构成非劣效检验。若 ΔAA 为正但 ΔTA 低于 −1 pp，报告安全与效用的取舍。若 `inversion_failures` 非零，应同时报告失败比例及原始结果，不能把差值全部归因于对成功净化的优势。单种子不报告标准差。

### v5 第 5 章可用的实验设计表述

> E8 沿用 E5 的同步异构设置，比较在线预测控制与训练后模型净化。对每种攻击及随机种子，我们将 FedPurify 应用于 FD-Mean 训练得到的第 80 轮学生副本，并在相同测试集上评价 FD-Mean、EG+F、FD-Mean + FedPurify 和 FedKIND 的 TA 与 AA。为刻画投毒停止时的安全性，我们对第 50 轮学生副本独立重复上述比较。各方法共享初始模型、客户端划分与投毒计划。净化副本不参与后续联邦训练。主配置按作者实现给定目标类别 0，净化阶段不访问真实样本。

若使用 `--window`，补充说明对第 21–50 轮的每个 FD-Mean 快照分别从头执行净化并按种子计算窗口均值。该结果描述每个快照单独获得计算预算后的表现，不能表述为原始 FedPurify 的在线防护效果。
