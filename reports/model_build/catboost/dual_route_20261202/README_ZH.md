# CatBoost 双路线正式结果（A＋B，GPU 优先续跑包）

日期 2026-12-02｜数据封版 `5d57508f09249cf50b1a2e52`｜目的 `RESEARCH`｜设备 `CPU`（12 worker）

## 运行身份

| 项目 | 路线 A | 路线 B |
|---|---|---|
| run_id | `catboost-a` | `catboost-b` |
| 状态 | `EXPERIMENT_COMPLETE` | `EXPERIMENT_COMPLETE` |
| 开发期任务 | 26,604 | 13,536 |
| 测试期任务 | 5,405 | 4,136 |
| 核心 ZIP | `catboost-a_gpu_priority_core.zip`（56.3 MB） | `catboost-b_gpu_priority_core.zip`（53.8 MB） |
| ZIP SHA-256 | `dbb234255f9d8488cfbe45ffa283aafd9f8d79523e4bc3c6d00ac696d9389656` | `9daa4f7edddcabf9d32eb85a3e41b826260f7e8624781bab23351b298fa4edc0` |

## 执行过程要点

1. **环境**：包要求 64 位 Python 3.11，本机默认 3.13。使用 Python 3.11.9 嵌入式发行版独立部署（`D:\py311`），并解压包内 42 个 `cp311` 离线轮子（含 catboost 1.2.8）。
2. **续跑**：在旧 CPU 运行目录（`catboost-a`，9,473 个已完成任务）上原地续跑，保留同一运行 ID 与全部已完成产物；新包校验后逐条复用成功记录。
3. **GPU 实测（结论：本机不适用）**：

   | 配置 | 吞吐 |
   |---|---:|
   | GPU 4 路并发 | 2.1 次/分钟 |
   | GPU 1 路 | 1.1 次/分钟 |
   | GPU 2 路 + CPU 12 | 4.9 次/分钟 |
   | **纯 CPU 12 worker** | **57.7 次/分钟** |

   GPU 探针（合成数据 1/2/4 路：24.5s / 8.7s / 7.3s）显示单次拟合更快，但真实任务数据仅约 500×330，显存搬运与内核启动开销盖过算力优势；8 GB 显存下 4 路并发互相争抢。最终采用纯 CPU。
4. **性能设置**：把 Windows 电源计划从"平衡"改为"高性能"，实测吞吐从 3.0 提升到 10+ 次/分钟。
5. **中断处理**：调试期间强制中止留下 4 条 `RUNNING` 任务记录，已从 `development/tasks/*.json` 清除并重跑；原 `tasks.parquet` 备份为 `tasks.parquet.bak`。这些任务无产物，不影响已完成的拟合。
6. **设备混合**：A 路线最终混入 48 个 GPU 拟合（其余 2.6 万为 CPU）。包本身按实际后端统计并报告同后端敏感性，但跨设备配对可能同时反映宏观信息与计算后端差异，解释时需注意。

## 主要结果（详见两份报告）

路线 A 的配对主损失（8 周区块、194 周，正值表示右侧损失更低）：

- `000985.SH` 回归，M → M+Z：−0.006981 [−0.016786, +0.002966]
- `000905.SH` 分类，M → M+Z：+0.031422 [−0.074034, +0.117190]
- `000985.SH` 分类，M → M+Z\*：−0.038930 [−0.097685, +0.002884]

三组区间均跨零，未见显著正向增量。完整结果、各宏观组消融、预警工作点与设备表见 `report.md` 与 `tables/`。

## 复现

```powershell
Set-Location D:\mlec_pkg
D:\py311\python.exe -B -X utf8 -m scripts.market_state.experiments.catboost_run pipeline `
  --route A --run-id catboost-a --resume --execute --device cpu --cpu-workers 12 `
  --output-root "D:\大学\学习\大二秋冬\经济学中的机器学习\cb_results"

D:\py311\python.exe -B -X utf8 -m scripts.market_state.experiments.catboost_run pipeline `
  --route B --run-id catboost-b --route-a "<catboost-a 目录>" --resume --execute `
  --device cpu --cpu-workers 12 --output-root "D:\大学\学习\大二秋冬\经济学中的机器学习\cb_results"
```

完整运行目录（A 约 1 GB、B 约 0.7 GB）保留在本机，可按约定渠道交接；本分支只放报告、表图、清单、锁与两个核心 ZIP 的 SHA-256。
