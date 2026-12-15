# 新版 VCAA 本地验证记录

- 环境：CPU，PyTorch 2.10.0+cpu，torchvision 0.25.0+cpu，SciPy 1.17.0（仅用于独立数学对照，不是新版求解器运行依赖）；不同于原 requirements 的 CUDA 环境。
- `python -m compileall -q`：修改模块编译通过；`bash -n run-fl.sh`：通过。
- 相关测试命令（97 passed）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  tests/test_vcaa_contribution.py tests/test_vcaa.py tests/test_method_switches.py \
  tests/test_runner_outputs.py tests/test_vcaa_niabd_synergy_regression.py \
  tests/test_v3_result_validation.py tests/test_v3_integrity.py --disable-warnings
```

覆盖预算精确投影、无预算模式、零预算、全滞后与最小预算放宽、一般多级 lag、单教师、空候选/行动集合、真实标签联合监督目标、JSD/KL 目标、非有限输入、未收敛拒绝、原准入历史保持、教师 ID 权重绑定、概率聚合、旧版行为回归。

- 60 个随机凸优化问题（2–20 个教师，50 或 500 个代理样本）：全部满足预算和 `gap<=1e-7`，独立 SciPy SLSQP 60/60 成功。新版目标值与参考解的最大差约 `8.73e-8`，新版最大迭代次数 12。此为数学测试，不是模型准确率结果。
- 真实 runner 的 4 组 CPU 端到端冒烟运行：sync / process-semi-async × vcaa / vcaa-niabd。使用本地临时生成的 120 条训练、30 条测试 FEMNIST 形状张量，2 个 SmallCNN 教师、2 轮、12 个代理样本、balanced training、T=2、无攻击。所有命令退出码 0，每组产出完整两轮 CSV、summary、admission/defense/runtime CSV 和新版 manifest；用 `validate_frame` 与辅助 CSV 验证器逐组通过。同步组两轮均执行学生更新，半异步组第 1 轮更新、第 2 轮在实际时效检查后无行动教师并正常跳过；不是正式数据集性能验证，也未声称覆盖 GPU 实际调度。

```bash
# 每种 runtime 和 method 分别执行以下命令，DATA 指向临时合成 FEMNIST 数据
python -u experiment_runner.py --dataset "$DATA" --dataset-name femnist \
  --rounds 2 --epochs 1 --batch-size 8 --num-clients-list 2 --seeds 2 \
  --partition-schemes iid --proxy-dataset-size 12 --runtime "$RUNTIME" \
  --runtime-profile configs/runtime_homogeneous.json --runtime-warmup-rounds 1 \
  --soft-deadline-s 3 --hard-deadline-s 10 --rpc-timeout-s 1 \
  --server-architecture small_cnn --client-architectures small_cnn,small_cnn \
  --device cpu --server-device cpu --client-device cpu --num-workers 0 \
  --auxiliary-num-workers 0 --client-torch-threads 1 --attack none \
  --attack-condition clean --method "$METHOD" --vcaa-contribution-mode opt-budget \
  --vcaa-contribution-budget .25 --niabd-warmup-rounds 1 --training-policy balanced \
  --server-distill-epochs 1 --outdir "$OUT"
```

限制：未执行整个仓库的所有长时训练测试、未运行 GPU、未获取旧实验结果目录及数据集；因此不能保证正式实验结果、性能提升或进程运行时间完全重现。本地验证的合成数据和结果不作为论文实验数据交付。
