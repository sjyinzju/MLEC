# 优化版 Random Forest 运行说明（run `f0029a2fabf0bdba30660a34`）

## 运行概况

| 项目 | 值 |
|---|---|
| 模型 / 套件 | `random_forest` / `core`（M、M+Z、M+Z\*） |
| 开发期拟合 | 28,944（24 个市场×任务×信息集组） |
| 测试期拟合 | 5,969 |
| 失败 | 0 |
| 状态 | `TEST_COMPLETE`（B 完成、已锁参、C 完成、报告已重算） |
| 运行目录 | 364,564 个文件，8.197 GiB |

## 本次需要说明的一个代码修复

包内 `scripts/market_state/experiments/forest_reporting.py` 在 `forest_tables()` 中有一处复制粘贴错误：

```python
path = directory / 'perturbed_losses.parquet'
if path.is_file():
    frame = pd.read_parquet(path)
    probability_rows.append(frame.assign(**meta))   # ← 错误：扰动损失表被塞进概率证据集合
    for name, value in meta.items():
        frame[name] = value
    perturbation.append(frame)
```

后续 `probability_metrics()` 会把该表当成概率表，访问 `observed_state_id` 失败：

```
AttributeError: 'DataFrame' object has no attribute 'observed_state_id'
```

影响范围：**仅报告生成**。全部 B/C 拟合、锁参、评分、逐周预测与损失均已正常写出；流水线在最后 `summarize` 阶段中断。

处理：删除上面标注的那一行（其余不动），然后单独重跑
`python -m scripts.market_state.experiments summarize --model random_forest --run <run> --stage test`，
用时 2,172 秒，生成 27 张表、8 张图和 `report.md`。模型结果未受任何影响，未重新训练。

原始文件已备份为 `forest_reporting.py.bak`。

## 关于归档

包内 `export` 会对运行目录 **364,564 个文件**逐个计算 SHA-256 并压缩，实测速率约 0.3 MB/min；无压缩 ZIP 同样只有约 20 MB/min（每条目在 Windows 上的开销），都不可行。

因此本分支不提供 ZIP 回执，改为：

- 运行目录原样保留在产出机器上（8.197 GiB），可直接整目录交接；
- `RUN_FINGERPRINT.txt` 记录文件数、总字节数，以及 `manifest.json`、`selection.lock.json`、`tasks.parquet`、`report.md`、`environment.json` 的 SHA-256，用于核对交接目录的完整性。

## 主要结果

报告见 `report.md`。核心结论：在独立调参口径下，三类对照（M→M+Z、M→M+Z\*、M+Z→M+Z\*）在 4 个市场上**没有任何一个区间全为正**；分类仅有 1 例区间全负（000300，M→M+Z），回归四组区间全部跨零。相比上一版 Random Forest，宏观信息的负向幅度明显缩小，但仍无可检测的正向增量。
