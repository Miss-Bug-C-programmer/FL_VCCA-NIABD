# FedKIND Edge R1 补跑说明

适用于原实验包中断在 E6 / BadNets / seed 20 / no_nll 的情形。R1 在独立目录使用修订代码，沿用原实验的绝对输出路径、数据集、攻击计划及外部运行轨迹。旧目录里的 niabd.py 即使已经手工改过，也无需恢复或再次修改。

## 在 Featurize 补跑 priority30

在原来的 Python 环境中操作。将压缩包放到 /home/featurize/work，与原 FedKIND_Edge_Study 目录并列。每次重新开终端都要先激活原环境。原代码与原实验结果应保留在原路径。

```bash
set +e
cd /home/featurize/work
unzip -q FedKIND_Edge_Study_R1.zip
cd FedKIND_Edge_Study_R1
bash resume_priority30.sh --check
```

预检成功后执行以下命令。重复执行 --run 也会先校验已有结果。

```bash
bash resume_priority30.sh --run
```

- 默认读取 /home/featurize/work/FedKIND_Edge_Study/results_fedkind_edge_30。使用其他原结果目录时，两条命令都加上 `--out /原结果根目录`，该目录下应有 edge_c32_s64_e128_server3_attack21-125_proxy500。
- 由首项启动记录取得原数据集路径并检查原解释器。终端重启后若提示 Python 路径变化，激活原环境，确认 `python -c 'import sys; print(sys.executable)'` 与记录一致。如此前通过 PYTHON 变量选定了解释器，请恢复原设置。
- 原包顺序对应的第 29 项是 no_nll，第 30 项是 lag0。若前 28 项都通过核验，后两项均未完成，预检会显示“已校验 28/30，待运行 2 项”。已完成且校验通过的任务保持原样。缺少前 28 项中的某个收据时会停止，避免误从头运行整批。
- --run 在检查结果目录锁、GPU、配对输入及失败日志后，将匹配本次故障的 no_nll 目录整体改名至同级的 interrupted_随机标识/no_nll，并打印 [ARCHIVE] 路径。只有原版、没有完成记录、启动协议正确且末次异常对应 NIABD 单教师越界时才自动归档。其他中断需按日志单独处理。原目录已手工移走时可直接执行预检。
- 每个未完成任务都从第 1 轮重新运行至第 200 轮。半异步队列无法从原中断点可靠还原。已经归档的前 17 轮不会拼入正式结果。重放外部事件无法保证实际进程调度逐轮一致。
- 30 项全部通过后，重跑此入口不会启动新的训练。请勿同时启动另一个批跑。

## 继续汇总和后续阶段

复用预检输出中的两条 export 命令，在当前终端设置 OUT_ROOT 和 DATASET。后续使用 R1 目录中的脚本。若另开终端，可再次运行 --check 查阅原路径。

```bash
bash run_priority.sh --stage priority30 --audit
bash run_priority.sh --stage priority30 --summary
# 需要继续下一批实验时执行
bash run_priority.sh --stage priority54
```

## 版本与复核

| 对象 | SHA-256 |
|---|---|
| 原 Edge 训练源码 | `12bab2ebad413b2de2a44ad3a3e20eb6c48a68871b829dba971d3b342a81bdd5` |
| R1 训练源码 | `31e73577fadcb2fce8895b21d8de2227ac0cecd004ceb4685051cc21fed92d29` |
| R1 的 niabd.py | `2865d8c764e641b50c5ad1657b3299355985cd50ed6fe9ac239993836c43daed` |

训练摘要的计算范围与原包一致。这个范围内只修改 niabd.py 的两行。所需排名超出可用参考教师数量时返回全 False 的候选掩码，保留原共识门槛和后续净化逻辑。原版在这一条件且学生信息量达标时会异常退出，因此完整收据对应的成功运行未经过该崩溃路径。

启动检查仍以 R1 的固定训练摘要为准。旧版摘要供核验已完成任务和识别本次失败记录使用。收据、启动协议、运行 UID、200 轮覆盖、配对输入、批次、配置及原记录中的文件摘要继续接受核验。旧版收据与原文件不改写，新任务记录 R1 摘要。汇总文件 runs.csv 保留每一项的 sources，VALIDATED.json 增加 training_sources 计数。报告实验时应保留这两种来源及修复说明。

核对文件可在 R1 解压目录执行 `sha256sum -c R1_SHA256SUMS`。用 `python -m study.check` 复核任务矩阵，用 `python -m pytest -q tests` 检查源码。tests/test_edge_resume.py 在临时目录内构建最小测试记录并替代 GPU 训练调用，验证补跑、重复执行和错误分支。测试记录不包含性能数据。
