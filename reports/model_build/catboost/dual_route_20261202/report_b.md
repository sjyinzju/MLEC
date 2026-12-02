# CatBoost 联合学习与分阶段增量比较

运行 catboost-b，路线 B，阶段 历史测试 C。

正式设计使用原四市场的周度未来 20 个交易日。区间基于同周差值，正值表示右侧损失较低。主区块 8 周，另保留 4 周和 12 周、年度结果和单侧检验。历史 C 期在早期实验中已经查看。

选参、概率处理及预警工作点使用各自开发数据。

主表使用全部登记周和种子。设备表按实际拟合后端统计，同后端敏感性只纳入左右预测及全部种子使用同一后端的周。跨设备配对可能同时反映宏观信息和计算后端的影响。

## 配对主损失

- 000852.SH regression，correction_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH classification，joint_M+Z_star → correction_M+Z_star，194 周，+0.008200 [-0.033158, +0.040793]。
- 000985.SH regression，correction_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000852.SH regression，correction_M → correction_M+Z，194 周，+0.000000 [+0.000000, +0.000000]。
- 000852.SH classification，correction_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH regression，joint_M+Z → correction_M+Z，194 周，+0.012175 [+0.006771, +0.017682]。
- 000985.SH regression，joint_M+Z_star → correction_M+Z_star，194 周，+0.009284 [-0.001067, +0.021354]。
- 000985.SH regression，anchor_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000905.SH classification，correction_M+Z → correction_M+Z_star，194 周，-0.000416 [-0.015528, +0.011667]。
- 000905.SH regression，anchor_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000905.SH regression，joint_M+Z → correction_M+Z，194 周，+0.008496 [+0.000673, +0.015813]。
- 000852.SH classification，correction_M → correction_M+Z，194 周，-0.024129 [-0.060492, +0.008038]。
- 000985.SH classification，joint_M+Z_star → correction_M+Z_star，194 周，-0.005952 [-0.039176, +0.017964]。
- 000852.SH classification，anchor_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000985.SH classification，anchor_M → correction_M+Z，194 周，-0.024056 [-0.077511, +0.013262]。
- 000985.SH classification，correction_M → correction_M+Z_star，194 周，-0.031014 [-0.076649, +0.001028]。
- 000300.SH regression，correction_M → correction_M+Z，194 周，+0.001006 [-0.001274, +0.003866]。
- 000905.SH regression，correction_M → correction_M+Z，194 周，+0.000000 [+0.000000, +0.000000]。
- 000905.SH classification，correction_M → correction_M+Z，194 周，+0.016861 [-0.033653, +0.065825]。
- 000300.SH classification，anchor_M → correction_M+Z，194 周，-0.017972 [-0.060379, +0.011015]。
- 000985.SH classification，correction_M → correction_M+Z，194 周，-0.010187 [-0.023594, -0.001362]。
- 000300.SH classification，correction_M → correction_M+Z，194 周，+0.000976 [-0.012831, +0.025868]。
- 000300.SH classification，anchor_M → correction_M+Z_star，194 周，-0.012608 [-0.050646, +0.012866]。
- 000985.SH regression，anchor_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000905.SH regression，joint_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000905.SH classification，joint_M+Z → correction_M+Z，194 周，-0.110959 [-0.206516, -0.007495]。
- 000905.SH regression，anchor_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH classification，correction_M → correction_M+Z_star，194 周，+0.006339 [-0.008424, +0.034051]。
- 000905.SH classification，joint_M → correction_M，194 周，-0.096398 [-0.180884, -0.028053]。
- 000300.SH regression，joint_M+Z_star → correction_M+Z_star，194 周，+0.010324 [+0.003995, +0.018645]。
- 000905.SH regression，anchor_M → correction_M+Z，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH classification，correction_M+Z → correction_M+Z_star，194 周，+0.005364 [+0.001598, +0.010432]。
- 000905.SH classification，anchor_M → correction_M+Z_star，194 周，-0.079954 [-0.186131, -0.004129]。
- 000905.SH regression，correction_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH regression，joint_M → correction_M，194 周，+0.005225 [-0.001124, +0.009980]。
- 000905.SH classification，correction_M → correction_M+Z_star，194 周，+0.016445 [-0.033683, +0.055643]。
- 000985.SH classification，joint_M+Z → correction_M+Z，194 周，-0.001539 [-0.019375, +0.011573]。
- 000852.SH classification，joint_M+Z_star → correction_M+Z_star，194 周，+0.002325 [-0.046188, +0.054361]。
- 000300.SH classification，anchor_M → correction_M，194 周，-0.018948 [-0.084666, +0.020081]。
- 000852.SH regression，joint_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000852.SH regression，anchor_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH regression，correction_M+Z → correction_M+Z_star，194 周，-0.006231 [-0.011924, +0.000467]。
- 000985.SH classification，anchor_M → correction_M，194 周，-0.013868 [-0.056157, +0.016863]。
- 000300.SH regression，anchor_M → correction_M+Z，194 周，+0.006231 [-0.000467, +0.011924]。
- 000985.SH regression，anchor_M → correction_M+Z，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH regression，correction_M → correction_M+Z_star，194 周，-0.005225 [-0.009980, +0.001124]。
- 000852.SH regression，anchor_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH regression，anchor_M → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000985.SH classification，joint_M → correction_M，194 周，-0.013868 [-0.056157, +0.016863]。
- 000852.SH classification，joint_M+Z → correction_M+Z，194 周，-0.065258 [-0.156334, +0.023651]。
- 000852.SH regression，correction_M+Z → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000985.SH regression，correction_M+Z → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000985.SH classification，correction_M+Z → correction_M+Z_star，194 周，-0.020826 [-0.055499, +0.003318]。
- 000985.SH classification，anchor_M → correction_M+Z_star，194 周，-0.044882 [-0.130776, +0.015437]。
- 000852.SH classification，anchor_M → correction_M+Z，194 周，-0.024129 [-0.060492, +0.008038]。
- 000852.SH classification，anchor_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000985.SH regression，correction_M → correction_M+Z，194 周，+0.000000 [+0.000000, +0.000000]。
- 000852.SH regression，joint_M+Z → correction_M+Z，194 周，+0.007240 [-0.002831, +0.018426]。
- 000985.SH regression，joint_M+Z → correction_M+Z，194 周，+0.006981 [-0.002966, +0.016786]。
- 000905.SH classification，joint_M+Z_star → correction_M+Z_star，194 周，-0.000936 [-0.120669, +0.098280]。
- 000852.SH classification，joint_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000300.SH regression，anchor_M → correction_M，194 周，+0.005225 [-0.001124, +0.009980]。
- 000300.SH classification，joint_M+Z → correction_M+Z，194 周，-0.006527 [-0.048414, +0.023259]。
- 000905.SH regression，joint_M+Z_star → correction_M+Z_star，194 周，+0.006846 [-0.000747, +0.016359]。
- 000300.SH classification，joint_M → correction_M，194 周，-0.018948 [-0.084666, +0.020081]。
- 000905.SH regression，correction_M+Z → correction_M+Z_star，194 周，+0.000000 [+0.000000, +0.000000]。
- 000852.SH classification，correction_M+Z → correction_M+Z_star，194 周，+0.024129 [-0.008038, +0.060492]。
- 000905.SH classification，anchor_M → correction_M+Z，194 周，-0.079537 [-0.191497, +0.001851]。
- 000852.SH regression，anchor_M → correction_M+Z，194 周，+0.000000 [+0.000000, +0.000000]。
- 000985.SH regression，joint_M → correction_M，194 周，+0.000000 [+0.000000, +0.000000]。
- 000852.SH regression，joint_M+Z_star → correction_M+Z_star，194 周，+0.008457 [-0.001632, +0.019771]。
- 000905.SH classification，anchor_M → correction_M，194 周，-0.096398 [-0.180884, -0.028053]。

## 核心表

- [A 路线三信息集分类成绩](tables/catboost_joint_classification.csv)
- [A 路线三信息集回归成绩](tables/catboost_joint_regression.csv)
- [三状态分类与朴素基准](tables/core_classification.csv)
- [七项原单位回归与五维损失](tables/core_regression.csv)
- [开发期锁定的预警工作点及检出](tables/warning_value.csv)
- [原生、最终及历史概率质量](tables/catboost_probability_quality.csv)
- [逐类支持、排序与极端概率](tables/catboost_probability_by_class.csv)
- [入围种子损失](tables/catboost_selection_stability.csv)
- [朴素基准配对区间](tables/catboost_baseline_pairs.csv)
- [拟合设备与已选预测覆盖](tables/catboost_backend_coverage.csv)
- [配对设备覆盖与同设备平均损失差](tables/catboost_backend_pair_coverage.csv)
- [锚点与修正的设备配对覆盖](tables/catboost_mechanism_backend_pairs.csv)
- [三组同口径配对增益与敏感性](tables/macro_increment.csv)
- [五组宏观重要性](tables/catboost_group_importance.csv)
- [进入树的宏观及交互列](tables/catboost_macro_features_used.csv)
- [月内和 13 周宏观扰动](tables/catboost_group_perturbation.csv)
- [零强度比例](tables/catboost_zero_strength_rate.csv)
- [金融锚点、三种修正及正强度对照](tables/catboost_mechanism_comparisons.csv)
- [历史模型描述性对照](tables/catboost_cross_family_reference.csv)
- [非线性主检验 Holm 校正](tables/catboost_primary_holm.csv)

A 的运行 catboost-a。逐月冻结 M 权重。B 的训练误差由固定参数的严格时间折外预测构造。机制比较与主协议的直接联合估计并列呈现。两路线 C 在同周重算。

宏观分裂和扰动变化描述模型依赖。实际预测贡献来自配对样本外损失。
