# MLEC CatBoost 双路线运行说明

这个包包含冻结的 M、原 Z、增强 Z*、原研究契约、源码、配置和技术回执。需要可写的解压目录和 64 位 Python 3.11。Windows x64 包含锁定运行依赖的离线 wheel，Linux 入口使用联网安装。两条正式路线统一使用 CPU。计划和技术验收见 reports/model_build/catboost/。

## 先 A 后 B

1. Windows 双击 CHECK_WINDOWS.cmd。它核验文件哈希、环境和数据，输出预检。Linux 对应命令为 `bash CHECK_LINUX.sh`。
2. Windows 双击 START_A_WINDOWS.cmd 或执行 `bash START_A_LINUX.sh`。A 自动完成完整开发选择、锁定、月度 C、报告和核心结果导出。
3. A 完成后，双击 START_B_WINDOWS.cmd 或执行 `bash START_B_LINUX.sh`。B 从同一结果根寻找唯一完成的 A。如有多次 A 运行，请显式指定其路径。
4. 技术复验可单独运行 SMOKE_WINDOWS.cmd 或 `bash SMOKE_LINUX.sh`。它用两个开发月选择，并用另外两个开发月演练后续阶段，结果有独立身份。

Python 环境已装好时，也可用固定 ID 明确执行这两条命令。

```powershell
python -m scripts.market_state.experiments.catboost_run pipeline --route A --run-id catboost-a --resume --execute
python -m scripts.market_state.experiments.catboost_run pipeline --route B --run-id catboost-b --route-a results/catboost/catboost-a --resume --execute
```

中断后重用相同命令、结果根、运行 ID 和 A 路径。两条路线可独立续跑。可通过 `--cpu-workers` 调整外层并行，固定每个估计器一个线程。原始数据可搬到同内容目录，通过 `--data-root` 指定。同伴只需包内的数据目录。

## 检查、报告和导出

```powershell
python -m scripts.market_state.experiments.catboost_run plan
python -m scripts.market_state.experiments.catboost_run summarize --run results/catboost/catboost-b --stage test
python -m scripts.market_state.experiments.catboost_run export --run results/catboost/catboost-b
```

保留两个完整运行目录和各自的 *_core.zip、*.zip.json。B 的运行目录依赖 A 的冻结模型。ZIP 清单覆盖其所有成员，完整运行目录由每个任务的逐文件清单及锚点哈希维护。提交结果时使用独立结果分支，附两份核心 ZIP 的 SHA-256 与运行 ID。并列展示同周结果、区间、基准、零修正比例及正修正强度的对照。

CPU 允许经本机实测的 Plain 和 Ordered 组合。CatBoost 自带 CUDA 接口，GPU 环境选项是单进程、设备 0、Plain 和 SymmetricTree，去掉 CPU 的 random_strength。运行 `python -c "from scripts.market_state.experiments.catboost_probes import numeric_probe; print(numeric_probe()['gpu'])"` 可显式运行小型兼容探针。本机驱动返回 0 个可用设备。交付的正式配置和回执均锁定 CPU。CUDA 探针结果独立保存。
