# VCAA v10 — 时效约束下的知识贡献优化

本补丁基于用户提供的 `FL_VCCA-NIABD(1).zip` 原始源码，不改变 NIABD、客户端训练、代理数据划分、攻击计划或优化器的实现。历史 VCAA 默认行为仍然是 `legacy`，新版由 `--vcaa-contribution-mode opt-budget` 显式启用。`vcaa` 和 `vcaa-niabd` 两个方法名保持原样，便于与旧实验对照；新算法的 lineage 为 `vcaa-v10-staleness-constrained-contribution`。

## 1. 执行实验

把 ZIP 解压到原项目的上级目录，合并同名 `FL_VCCA-NIABD` 源码目录（已有 dataset、结果目录、Git 仓库均不需要删除），然后执行：

```bash
cd /home/featurize/work/FL_VCCA-NIABD
bash run-fl.sh
```

默认沿用用户原脚本实际启用的混合架构单元：CIFAR-10，ResNet18V2 学生、10 ResNet18V2 + 10 MobileNetV2 教师，20 客户端、80 轮、原 4 种攻击和 3 个种子，进程半异步运行。只运行 `vcaa`、`vcaa-niabd`，即 4 × 3 × 2 = 24 次。原脚本中的训练及运行超参数原样保留，新增的优化参数另列。

- 原结果根目录默认 `results_formal_v14_80r_matched_semi`；仅读取相应 baseline 的攻击计划和已有 runtime trace，不重跑 baseline 或 NIABD-only。历史 baseline 不完整或攻击计划缺失时脚本报错，不会擅自重跑或改写。若缺 runtime trace，则按原 profile/seed 再生成逻辑运行轨迹并显示警告。真实进程时延和消费顺序仍可能因系统负载、训练反馈和优化耗时而改变。
- 新结果根目录默认 `results_formal_v15_80r_process-semi-async_opt-budget_B0.25_D0.25_F0.1_P1.0`。原结果与新结果目录必须分离；只跳过配置匹配、实际 80 轮齐全且包含新版求解诊断的完整结果。不完整的新结果目录先备份。
- `OLD_OUT`、`OUT`、`REPO_DIR`、`VENV_ACTIVATE` 可通过环境变量覆盖。`ALL_CELLS=1` 启用原脚本中注释掉的四种同构配置（加混合配置共 120 次）。
- 可先小规模验证一个种子、一种攻击：`SEED_LIST="2" ATTACK_LIST="badnets" bash run-fl.sh`。这仍然运行正式 80 轮配置；不是缩减训练轮次的冒烟实验。
- 如已有同步 baseline 及攻击计划：`RUNTIME=sync OLD_OUT=results_formal_v14_80r_matched bash run-fl.sh`。

## 2. 核心公式与代码对应

对已准入行动集合 A 中每个教师 i，预先从其未净化 logits 计算蒸馏温度 T 下的真实标签概率矩阵 `true_probs[i,p] = softmax(Z_i[p]/T)[y_p]`。沿用旧 VCAA 的硬有效性检查、PC/EC/TC、Median–MAD 内容准入、历史信息量门控，取已有的温度 1 的平均 JSD `D_i` 和连续新鲜度 `f_i`。

```
pi_i = f_i / sum_j f_j
min_alpha J(alpha) = -mean_p log(sum_i alpha_i * true_probs[i,p])
                     + lambda_D * sum_i alpha_i * D_i
                     + lambda_F * sum_i alpha_i * log(alpha_i / pi_i)
s.t. alpha_i >= 0, sum_i alpha_i = 1, sum_i alpha_i * lag_i <= B_eff
```

`vcaa_contribution.py` 使用 NumPy float64 的复合镜像下降，通过指数倾斜实现 KL 投影，保持单纯形和预算可行性；对默认 lag∈{0,1} 使用精确的两组质量投影。利用平滑项一阶下界与 KL 正则项的精确约束最小化计算全局目标最优性 gap，达到容差后返回权重。未收敛直接报错，不静默切换旧版公式。极小真实标签概率以 `1e-12` 作为数值下界，并记录触发次数；极端下溢新鲜度使用 float64 最小正规正数。正常范围不触发概率裁剪。

有效预算：`B_eff=max(B,min_i lag_i)`。若存在当前轮行动教师，`B_eff=B`；若没有足够新鲜的行动教师，选择最小必要预算放宽，使问题可行，并记录放宽轮次。最大允许 lag 为 1 时，`B_eff` 即滞后教师总贡献上界。预算为 0 时可保留零权重的行动教师身份，不改变 NIABD 接口；行动集合为空时不新增教师、不求解、不更新学生。`opt` 不使用显式预算。`legacy` 保留原乘法赋权。

`vcaa.py` 在原准入流程完成、历史写回前计算新权重；新权重以教师 ID 绑定，替换旧权重后再计算 ESS 等统计。旧 Sigmoid 权重仅在相同预测/行动集合上作为反事实诊断计算，不参与新版聚合。同步、半异步两个运行入口均消费新版 `aggregation_weights`，NIABD 只净化已准入教师，最终仍为温度概率加权聚合。新版本标记贯穿 manifest、CSV 和 checkpoint。

## 3. 新参数与最小消融

| 变量/CLI | 默认 | 用途 |
|---|---:|---|
| `MODE` / `--vcaa-contribution-mode` | opt-budget（run-fl.sh） | legacy / opt / opt-budget；独立 runner 默认 legacy |
| `BUDGET` / `--vcaa-contribution-budget` | 0.25 | 版本滞后预算 |
| `LAMBDA_D` / `--vcaa-contribution-lambda-d` | 0.25 | 加权 JSD 系数 |
| `LAMBDA_F` / `--vcaa-contribution-lambda-f` | 0.1 | KL 先验系数 |
| `PROXY_WEIGHT` / `--vcaa-contribution-proxy-weight` | 1.0 | 代理联合监督项系数 |
| `MAX_ITER` / `--vcaa-contribution-max-iter` | 1000 | 最大迭代数 |
| `TOL` / `--vcaa-contribution-tolerance` | 1e-7 | 最优性 gap 容差 |

预算和正则系数是待实验验证的建议初始值，不是论文已验证最优值。默认 lambda_F>0 时目标严格凸、解唯一。零 KL 消融使用确定性 Frank–Wolfe 与一维线搜索，可能需要更多迭代或预先指定更宽松的容差；它不保证唯一最优解，不能用有正则时的理论声明。

```bash
# 无预算优化对照
MODE=opt bash run-fl.sh
# 预算敏感性：在正式运行前确定选择协议
BUDGET=0.1 bash run-fl.sh
BUDGET=0.5 bash run-fl.sh
# 组件消融（建议先使用一个种子/攻击）
LAMBDA_D=0 SEED_LIST=2 ATTACK_LIST=badnets bash run-fl.sh
PROXY_WEIGHT=0 SEED_LIST=2 ATTACK_LIST=badnets bash run-fl.sh
```

默认仅重跑 VCAA-only 和 Full；旧版 VCAA/Full 直接作为对照。新优化在同步模式下仍能优化监督目标，但所有 lag=0 时预算不产生限制。若需证明预算的效用，需使用实际半异步对照，而非仅对比同步结果。

## 4. 结果指标

原有 round/summary/admission/runtime/defense/backdoor CSV 保留。新增字段见 `vcaa_contribution.py:OPT_ROUND_FIELDS`，不对旧 CSV 回填虚构数据。

- `vcaa_opt_proxy_nll`, `vcaa_opt_legacy_proxy_nll`, `vcaa_opt_prior_proxy_nll`：同一行动集合、未净化预测上的新版、旧版反事实及新鲜度先验代理 NLL。优化数据与评价数据为同一代理集，因此 NLL 仅用于机制评价，不能代替独立测试集 TA/AA。
- `vcaa_opt_weighted_jsd`, `vcaa_opt_legacy_weighted_jsd`, `vcaa_opt_kl_prior`：目标函数各项。
- `vcaa_opt_stale_mass`, `vcaa_opt_legacy_stale_mass`, `vcaa_opt_prior_stale_mass`：lag>0 教师总贡献；`vcaa_opt_weighted_lag` 是一般加权版本滞后。
- `vcaa_opt_budget_requested/effective/relaxed/active/violation`：预算配置、实际可行预算、放宽与激活/违反记录。论文中的固定预算保证只在未放宽轮次统计。需结合 `transaction_status` 排除中止更新轮次，旧版反事实不是旧方法的独立训练结果。
- `vcaa_opt_gap/iterations/time_s/status/converged/positive_teachers`：求解正确性、开销和有效权重。空行动集合没有求解目标，数值字段留空。
- admission/runtime CSV 的 `vcaa_opt_prior_weight`、`vcaa_opt_legacy_weight` 与实际 `normalized_aggregation_weight` 可用于重新绘制 Figure 9(b)/Figure 10(b)。

## 5. 修改文件与验证边界

新增 `vcaa_contribution.py`、`tests/test_vcaa_contribution.py`、`scripts/check_vcaa_opt_run.py`、`run-fl.sh`。修改 `vcaa.py`、`admission.py`、`federated_runtime.py`、`process_runtime.py`、`experiment_runner.py`、`result_schema.py`、`scripts/validate_v3_results.py`、`checkpointing.py`。原始 ZIP 中其他非 Git 源文件保持字节一致。旧的历史审计、构建清单、验证报告仍是旧版本资料，不应当当作新版验证证据；不要用旧 `build_full_zip.py` 重建本补丁。

本地完成 97 项相关测试、4 组 CPU 小型端到端训练及输出校验、60 个随机凸优化独立 SLSQP 对照。验证详见 `VCAA_OPT_VALIDATION.md`。正式 CIFAR-10/MNIST 数据、历史输出及 GPU 未包含在附件中，未实际运行用户的 20 客户端、80 轮 GPU 正式实验。包内不含 Git 历史、临时缓存或伪造正式结果。无需新增运行依赖（NumPy 和 Torch 已在原 requirements 中）。
