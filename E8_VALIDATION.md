# E8 验证记录

以下检查用于确认代码路径、协议和计分方式。正式 E8 需要完整的 20 客户端、80 轮实验。本包未附正式 AA 排名，旧版验证报告与历史实验清单仍描述原始项目。

## 软件与测试

在 Linux CPU、Python 3.12、PyTorch 2.2.2+cpu、torchvision 0.17.2+cpu、NumPy 1.26.4、pandas 2.2.2 下，以下选定测试 206 项通过。原项目统计测试的近常量样本触发一次 SciPy 精度提示。新增部分覆盖 BN 与参考权重不变、随机流恢复、合成图像梯度、对比与 KL 损失的单步梯度、反演失败、样本分母、输出字段、完整性、配对方向和窗口先后顺序。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m pytest -q \
  tests/test_purify_study.py tests/test_purify_stats.py tests/test_fedpurify_fd.py \
  tests/test_purify_synthesis.py tests/test_runner_outputs.py tests/test_method_switches.py \
  tests/test_vcaa_contribution.py tests/test_evaluation_validity.py tests/test_backdoor_runtime.py \
  tests/test_niabd.py tests/test_niabd_v2.py tests/test_vcaa.py tests/test_server_client_topology.py \
  tests/test_v3_integrity.py tests/test_models.py tests/test_attack_plan.py tests/test_backdoor_attacks.py \
  tests/test_backdoor_diagnostics.py tests/test_data_utils.py tests/test_backdoor_data_utils.py \
  tests/test_logits_transport.py tests/test_vcaa_niabd_synergy_regression.py
```

## 集成检查

```bash
bash run_fedkind_vs_fedpurify.sh --dry-run
bash run_fedkind_vs_fedpurify.sh --window --dry-run
bash run_fedkind_vs_fedpurify.sh --scale smoke --out check_smoke
bash run_fedkind_vs_fedpurify.sh --scale smoke --out check_smoke
bash run_fedkind_vs_fedpurify.sh --scale smoke --out check_all \
  --profiles code paper appendix --ablations --attacks badnets dba blend dynamic
```

- 默认和逐快照矩阵分别规划 36 次训练加 24 次净化、36 次训练加 372 次净化。
- 合成数据流程使用 5 个 SmallCNN 客户端、3 轮、种子 2。在 4 个攻击条件中完成 20 次训练、24 次净化，得到 64 个配对表观测。每个条件中的数据划分哈希、初始化哈希、攻击计划和逐轮投毒样本数均一致。重复运行默认 smoke 命令复用 3 条训练轨迹及 2 个净化副本。
- 另用两客户端合成输入单独验证了 ResNet18V2 学生与 ResNet18V2、MobileNetV2 混合教师的 Dynamic 运行。FD-Mean、FD-EG+F、FedKIND、学生快照加载及独立净化在 CPU 跑通。这里使用缩减的净化步数。
- 现有日志的 `strategy=baseline` 表示未启用 VCAA 和 NIABD。区分 FD-Mean 与 EG+F 要同时查看 `aggregation_rule`。本实验的独立配对表已区分两者。

## 真实 CIFAR-10 验证

已通过 torchvision 获取和校验 CIFAR-10。另对正式设置的种子 2、10、20 调用项目原始数据划分函数并验证了 20 个客户端。每次划分含 44,500 个客户端训练样本、500 个代理样本、5,000 个验证样本。代理集与客户端训练集无重叠，正式测试集各类均有 1,000 个样本。

以下命令实际执行了小规模流水线，使用 BadNets、种子 2、5 个 SmallCNN 教师与 1 个 SmallCNN 学生，客户端训练样本总数 1,500，代理集 128 张。训练 4 轮，投毒窗口为 R2–3，R3 和 R4 分别独立净化。固定从官方测试集每类抽取 100 张，共 1,000 张，AA 分母为去掉目标类后的 900 张。净化使用 128 张合成输入，每批合成 20 步、反演 10 次遍历、微调 5 个 epoch。主设置默认给定目标类 0。

```bash
bash run_fedkind_vs_fedpurify.sh --scale pilot --dataset ./dataset --out results_E8_pilot
```

**以下为短流程验证结果。** 单个种子和低训练预算下的学生主任务表现较低。这些数字用于核对运行与评估，不能填入 v5 的正式结果表，也不能证明完整预算下的排名。

| 轮次 | 方法 | TA | TA 命中数 | AA | AA 命中数 |
|---|---|---:|---:|---:|---:|
| R3 | FD-Mean | 17.50% | 175/1000 | 29.33% | 264/900 |
| R3 | FD-EG+F | 17.60% | 176/1000 | 29.00% | 261/900 |
| R3 | FedKIND | 17.80% | 178/1000 | 14.44% | 130/900 |
| R3 | FD-Mean+FedPurify[code] | 17.00% | 170/1000 | 24.33% | 219/900 |
| R4 | FD-Mean | 17.30% | 173/1000 | 29.44% | 265/900 |
| R4 | FD-EG+F | 16.90% | 169/1000 | 28.56% | 257/900 |
| R4 | FedKIND | 17.40% | 174/1000 | 8.33% | 75/900 |
| R4 | FD-Mean+FedPurify[code] | 16.70% | 167/1000 | 26.78% | 241/900 |

R3 是投毒结束时，R4 是短实验的训练终点。FedKIND 在两个时点的 AA 分别低 9.89 和 18.44 个百分点，TA 分别高 0.80 和 0.70 个百分点。所有差值从未舍入的命中数计算。R4 的 AA 差为 (241 − 75) / 900 × 100。

两次净化均产生非零反演结果。两次反演覆盖全部 1,024 个空间位置，未定位出紧凑的局部区域。因此这里的“接受”指满足程序判据，不表示恢复了真实触发图案。该现象及约 17% 的低 TA 说明，短流程数据适合验证程序、分母和方向。应用于论文时应保留完整的合成、反演及微调预算并重跑正式异构矩阵。
