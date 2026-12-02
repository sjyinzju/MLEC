# CatBoost 联合学习

运行 catboost-a，路线 A，阶段 历史测试 C。

正式设计使用原四市场的周度未来 20 个交易日。区间基于同周差值，正值表示右侧损失较低。主区块 8 周，另保留 4 周和 12 周、年度结果和单侧检验。历史 C 期在早期实验中已经查看。

选参、概率处理及预警工作点使用各自开发数据。

主表使用全部登记周和种子。设备表按实际拟合后端统计，同后端敏感性只纳入左右预测及全部种子使用同一后端的周。跨设备配对可能同时反映宏观信息和计算后端的影响。

## 配对主损失

- 000985.SH regression，M → M+Z，194 周，-0.006981 [-0.016786, +0.002966]。
- 000905.SH classification，M → M+Z，194 周，+0.031422 [-0.074034, +0.117190]。
- 000985.SH classification，M → M+Z_star，194 周，-0.038930 [-0.097685, +0.002884]。
- 000300.SH regression，M → M+Z，194 周，-0.005944 [-0.013239, +0.000549]。
- 000985.SH regression，M+Z → M+Z_star，194 周，-0.002303 [-0.009310, +0.003057]。
- 000905.SH classification，M+Z → M+Z_star，194 周，-0.110440 [-0.229203, +0.006157]。
- 000905.SH regression，M → M+Z，194 周，-0.008496 [-0.015813, -0.000673]。
- 000852.SH regression，M → M+Z_star，194 周，-0.008457 [-0.019771, +0.001632]。
- 000905.SH classification，M → M+Z_star，194 周，-0.079018 [-0.178927, -0.012427]。
- 000852.SH classification，M → M+Z，194 周，+0.041129 [-0.038049, +0.118776]。
- 000300.SH classification，M → M+Z_star，194 周，-0.020809 [-0.076601, +0.014726]。
- 000905.SH regression，M → M+Z_star，194 周，-0.006846 [-0.016359, +0.000747]。
- 000300.SH classification，M+Z → M+Z_star，194 周，-0.009364 [-0.064739, +0.028240]。
- 000300.SH regression，M+Z → M+Z_star，194 周，-0.004379 [-0.009014, -0.001022]。
- 000905.SH regression，M+Z → M+Z_star，194 周，+0.001650 [-0.004125, +0.006082]。
- 000985.SH classification，M+Z → M+Z_star，194 周，-0.016413 [-0.040453, -0.000775]。
- 000985.SH regression，M → M+Z_star，194 周，-0.009284 [-0.021354, +0.001067]。
- 000852.SH classification，M+Z → M+Z_star，194 周，-0.043455 [-0.092809, +0.007419]。
- 000985.SH classification，M → M+Z，194 周，-0.022516 [-0.058806, +0.004989]。
- 000300.SH regression，M → M+Z_star，194 周，-0.010324 [-0.018645, -0.003995]。
- 000852.SH regression，M+Z → M+Z_star，194 周，-0.001217 [-0.006017, +0.002551]。
- 000852.SH classification，M → M+Z_star，194 周，-0.002325 [-0.054361, +0.046188]。
- 000852.SH regression，M → M+Z，194 周，-0.007240 [-0.018426, +0.002831]。
- 000300.SH classification，M → M+Z，194 周，-0.011445 [-0.023273, -0.001930]。

## 核心表

- [三状态分类与朴素基准](tables/core_classification.csv)
- [七项原单位回归与五维损失](tables/core_regression.csv)
- [开发期锁定的预警工作点及检出](tables/warning_value.csv)
- [原生、最终及历史概率质量](tables/catboost_probability_quality.csv)
- [逐类支持、排序与极端概率](tables/catboost_probability_by_class.csv)
- [入围种子损失](tables/catboost_selection_stability.csv)
- [朴素基准配对区间](tables/catboost_baseline_pairs.csv)
- [拟合设备与已选预测覆盖](tables/catboost_backend_coverage.csv)
- [配对设备覆盖与同设备平均损失差](tables/catboost_backend_pair_coverage.csv)
- [三组同口径配对增益与敏感性](tables/macro_increment.csv)
- [五组宏观重要性](tables/catboost_group_importance.csv)
- [进入树的宏观及交互列](tables/catboost_macro_features_used.csv)
- [月内和 13 周宏观扰动](tables/catboost_group_perturbation.csv)
- [历史模型描述性对照](tables/catboost_cross_family_reference.csv)
- [非线性主检验 Holm 校正](tables/catboost_primary_holm.csv)

宏观分裂和扰动变化描述模型依赖。实际预测贡献来自配对样本外损失。
