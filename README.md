# FedKIND 端侧轻量化实验包 R1

**已有 priority30 结果，请先阅读 [R1 补跑说明](docs/R1_recovery.md)。** 在原环境中将本目录与旧实验目录并列放置，运行 `bash resume_priority30.sh --check`，预检通过后运行 `bash resume_priority30.sh --run`。R1 单独记录训练源码版本，保留原任务收据。后续阶段需使用预检输出的 OUT_ROOT 与 DATASET。全新实验按下方流程启动。

**推荐执行 84 次正式实验（57 Sync + 27 Process Semi-Async）**。沿用用户指定 GitHub lite 提交 `da8f2121f35187a881aa050942377cb006e095ff` 的模型实现，新增可分别控制客户端、服务器蒸馏与评估 batch 的训练入口。完整包已经包含训练源码、84 次优先级脚本、统计、MAC 计算、参考数据计划和验证程序，无需合并旧 ZIP。

## 1. 最终协议

| 项目 | 固定正式设置 |
|---|---|
| Server 学生 | 主实验全宽 ResNet18V2 |
| 端侧教师 | ResNet18V2-W0.25（base_channels=16），MobileNetV2-W0.50（width_mult=0.5） |
| Client 私有训练 batch | 32 |
| Client 共享代理推理与 Reverse KD batch | 32 |
| Server 代理蒸馏、VCAA/NIABD 代理前向 batch | 64 |
| Server val/test、AA 等纯评估 batch | 128 |
| 共享可信代理集 | 500，同一有序代理输入、标签只在服务器端控制器/监督接口中使用 |
| 协调轮次 | 200 |
| Client / Server epochs | 1 / 3 |
| 预热与攻击观察 | 1–20；21–125；126–200 |
| 数据 | CIFAR-10 与 MNIST；20 clients；Dirichlet alpha=0.5 |
| 随机种子 | 2、10、20 |
| 设备 | 一个 CUDA GPU，FP32，num_workers=0，process clients 单 Torch CPU 线程 |

**设计理由与限制。** 32 减少端侧单批激活；轻量网络参数显著小于全宽网络，且两个端侧网络具有不同 MAC 代价。Server 的训练 batch 保持 64，从而保留每次完整更新 8×3=24 个优化批。纯评估使用 128，以尝试减少大规模测试的批次数，FP32 前向评估不需要反向传播的激活。实际峰值依赖 GPU、驱动、并发与 allocator，未进行真实 4090 GPU 测量，不能保证实际显存/加速。batch 32 增加私有优化步，可能增加训练耗时；不能以端侧设计为理由声称训练更快。代理集 500 保留第四章统计口径；分批的形状可以不同，最终输出仍为同一 500×10 有序矩阵。详见 [端侧实验设计](docs/实验设计与代码核对.md)。

本版在固定提交的三个根目录文件中增加角色 batch 支持，具体见 docs/edge_role_batches.patch。旧 --batch-size 单独使用时仍有等 batch 的默认行为。正式封装通过显式 --client-batch-size 32 --server-batch-size 64 --server-eval-batch-size 128 传入。不可直接执行历史 run.sh 或 run-fl.sh 的旧默认设置。**旧 batch64 结果不与新协议混用，必须在新结果目录重跑拟报告的组合。** 旧训练轨迹与性能数据可作为历史记录独立保留。

## 2. 环境与数据

建议 Linux + Python 3.10/3.11，PyTorch CUDA 12.1，单卡 4090 48 GiB。仓库固定训练依赖见 requirements.txt。以下命令在解压后的父目录执行。

```bash
cd FedKIND_Edge_Study_R1
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install pytest scipy
python -m study.check
python -m pytest -q tests
nvidia-smi
```

数据使用 torchvision 原始本地目录，训练时 download=False。目录应包含 CIFAR-10 的 cifar-10-batches-py 与 MNIST/raw（含可读取的 IDX 训练及测试文件）；不含数据下载或模型权重。指定绝对路径、GPU 编号，并使用新结果目录。

```bash
export DATASET=/path/to/dataset
export OUT_ROOT=/path/to/results_fedkind_edge
export GPU=0
bash run_priority.sh --stage priority84 --list > tasks.csv
bash run_priority.sh --stage priority84 --client-plan > local_clients.csv
python -m study.model_budget > model_compute_budget_local.csv
```

逐客户端 CSV 给出每个 seed 下的真实私有样本数、client_batch 32 的批数、历史 64 的对比、共享代理批数、反向 KD 最大批数、数据索引哈希，以及半异步 slow tier、注入 compute factor 和上传延时。plans/client_reference.csv 是公开标签顺序下的参考计算；本地真实图片数据仍须校验。plans/model_compute_budget.csv 是实际模型构造后按 conv/linear MAC 计数的结果（不含激活、BN、内存访存等）。

## 3. 先测 GPU，再运行正式实验

分别运行全 20 个客户端的小型同步与进程半异步干净预跑（8 轮，隔离路径，正式统计不使用）。两个预跑都保留真实模型、真实代理规模、角色 batch 和 GPU 设置。若 GPU 显存不足或客户端注册失败，保留失败日志。不要启动多个实验并行抢占同一张 GPU；若需要改变任一角色 batch 或设备策略，应建立第二套统一协议并重新做配对。

```bash
bash run_priority.sh --stage pilot-sync --gpu 0
bash run_priority.sh --stage pilot --gpu 0
bash run_priority.sh --stage priority12 --seeds 2 --gpu 0
python -m study.priority_cost --stage priority84
```

最后一条根据已完成的正式实验收据计时，按运行模式/数据/学生/评估成本分组，未知组保留为空。8 轮预跑只用于资源检查，不能代替 200 轮训练计时。

## 4. 正式实验顺序

| 阶段 | 新增实验 | 增量 | 累计 |
|---|---|---:|---:|
| priority12 | E5/E6 BadNets B/F | 12 | 12 |
| priority30 | E5 BadNets V/N/EGF；E6 no_budget/no_nll/lag0 | 18 | 30 |
| priority54 | E1/E3/M5/M6 BadNets B/F | 24 | 54 |
| priority60 | E5 clean B/F | 6 | 60 |
| priority72 | E5/E6 Dynamic B/F | 12 | 72 |
| priority84 | E5 DBA、Blend B/F | 12 | 84 |
| priority90 | 可选 E6 clean B/F（动态环境干净效用） | 6 | 90 |

至少 60 次提供 BadNets 研究主线；72 次增加 Dynamic；84 次覆盖同步混合教师四类情况与两类半异步主场景；90 次再提供半异步无攻击效用。各阶段预先确定，不按中间结果淘汰种子。

```bash
bash run_priority.sh --stage priority12
bash run_priority.sh --stage priority30
bash run_priority.sh --stage priority54
bash run_priority.sh --stage priority60
bash run_priority.sh --stage priority72
bash run_priority.sh --stage priority84
# 如需动态环境无攻击对照，再运行：
bash run_priority.sh --stage priority90
```

以上为累计阶段，已完成且符合全部本版校验的任务自动跳过。也可直接运行 priority84。单任务：

```bash
bash run_priority.sh --stage priority84 --cell E6 --attack badnets --seeds 2 --method F --with-deps
bash run_priority.sh --stage priority84 --dry-run > exact_runner_commands.txt
```

--with-deps 自动纳入必要配对 B。--dry-run 输出真实 experiment_runner.py 传参；单独执行 raw 命令前需具备 profile、attack plan 和 runtime trace 文件。建议直接使用封装。原 run_study.sh 也使用新 batch，支持原阶段 core/factor/paper/rigorous/chapter/all 及子阶段（扩展选项，无需默认执行）。plans/priority84.csv 和其他清单每行一条完整封装命令。

## 5. 结果、验证与绘图

默认路径：
```
results_fedkind_edge/edge_c32_s64_e128_server3_attack21-125_proxy500/
  pilot_8r_c32_s64_e128/
  formal_200r_c32_s64_e128/<cell>/<attack>/seed_<seed>/<method>/
```

新路径防止旧记录混入。源码版本、命令、配对计划、轨迹和关键文件摘要由收据锁定。manifest 将记录角色 batch、代理大小与 client epochs；校验程序要求一致。没有完成记录的目录不得覆盖。中断时保留失败目录并归档，再启动该任务（半异步不支持直接恢复所有活跃队列和客户端状态）。只运行一个批跑，程序有结果目录锁。GPU 采样 gpu.csv、train.log、训练诊断和 teacher/runtime 日志用于实际性能分析。

```bash
bash run_priority.sh --stage priority84 --audit
bash run_priority.sh --stage priority84 --summary
python -m study.plot "$OUT_ROOT/edge_c32_s64_e128_server3_attack21-125_proxy500/formal_200r_c32_s64_e128/reports/priority84"
python -m study.priority_cost --stage priority84
```

汇总先检查完整的三个 seed、200 轮、UID、配对输入、指标有效性、预算/求解结果，再导出逐轮/逐 seed/配对差值与日志 CSV。新结果不能沿用历史论文的性能数字。图表只展示实际完成的对照；84 次没有 E1/E3 的 V/N 逐轮曲线及四攻击全半异步覆盖。请据此缩小论文中图表与声明，避免把未测试条件写成已验证结论。

## 6. 文件导航

- docs/实验设计与代码核对.md：端侧配置与跨模式公平性，数据/模型/研究问题映射。
- docs/单卡84次优先级方案.md：运行优先级、算力开销和必要/可选实验。
- docs/统计口径与验收.md：指标与论文分析边界。
- docs/源码审计.md、docs/edge_role_batches.patch：上游固定提交与实际代码差异。
- docs/验证记录.md：实测 CPU 测试与未验证事项。
- plans/：一项一行的命令清单、客户端批次参考、模型 MAC、源码清单。
- study/：角色 batch 固定协议、任务启动、分析、绘图和工时估算。
