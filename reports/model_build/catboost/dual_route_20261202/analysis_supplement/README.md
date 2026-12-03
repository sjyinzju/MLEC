# CatBoost 双路线分析补充（2026-12-03）

## 来源与完整性
- A: catboost-a_gpu_priority_core.zip, SHA-256 dbb234255f9d8488cfbe45ffa283aafd9f8d79523e4bc3c6d00ac696d9389656；包内 98/98 登记文件校验一致，另有 EXPORT_MANIFEST.json。
- B: catboost-b_gpu_priority_core.zip, SHA-256 9daa4f7edddcabf9d32eb85a3e41b826260f7e8624781bab23351b298fa4edc0；包内 155/155 登记文件校验一致，另有 EXPORT_MANIFEST.json。
- 对照原结果提交 35776f392192f7a513d95399cd10cb88410eb3ff，81 个既有 results/catboost 下文件与两包中的原件 Git blob 身份一致。
- 尚缺 174 个原始核心包文件（303778415 字节，未压缩），包括两路线开发及测试预测/损失/任务/选参证据、宏观特征使用表、预警曲线、B 路线完整机制比较表、折外锚点谱系、运行回执和原导出清单。此提交仅补入下面的紧凑机制表；原始文件仍需完整补传。禁止将本摘要视为全量数据已归档。

## 已补入的紧凑表
`catboost_b_positive_strength_core.csv` 从 B 包原 `catboost-b/tables/catboost_mechanism_comparisons.csv`（SHA-256 a6cc0771d8e1b1c1b8ae1b71c036f1c67e0671ac4a54a569c87c8c872124864e）筛取：
- stage=test, year=all, block_weeks=8，metric=log_loss 或 five_dimension_squared；
- right 以 positive_ 开头；4 市场×2任务×9比较，共72行，194周；
- 包含金融锚点、联合训练和仅金融正强度修正的对照；mean=左损失减右损失，正值表示右侧改善。
- lower/upper 为原表95%区间；p_one_sided 为原单侧 p 值，未额外进行多重比较校正；relative_improvement 为原相对改善（比例，不是百分数）。
- 数值保留9位有效数字，按 market_id/task/left/right 排序；源表和逐周数据仍作为正式复核依据。
- 本表 SHA-256: 075debe70405c90f5f0b19230cf0424f5709c53bcdb70180242f2f0bb735820c。

本次未重训、未改写任何既有实验结果，main 保持不变。原核心 ZIP 不包括完整训练模型资产及实际运行源码。
