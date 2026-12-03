# Group Lasso 与 PLS 扩展实验设计草案

版本 0.1｜2026-12-02｜适用现有 `market-state-research-v3.0` 封版数据与实验框架
定位：**探索性扩展（exploratory extension）**，不参与预注册四家族的主结论判定。

---

## 0. 为什么是这两个

| 模型 | 回答的问题 | 与前四家族的关系 |
|---|---|---|
| Group Lasso | 宏观信息是"整体无用"，还是"部分组有用、被冗余稀释"？ | 给出**组级稀疏选择**，与树模型的组扰动表互为印证 |
| PLS | 宏观块 224 列仅约 19 个有效维度，**先降维再建模**能否救回增量？ | 若 PLS 有增益 → 前四模型是表示问题；若无 → 信息本身弱 |

两者都是线性/低维方法，计算量比现有模型低两个数量级，适合在个人报告中作为"机制补充"。

---

## 1. 与现有框架的对齐

### 1.1 模型注册

`scripts/market_state/models/__init__.py` 的 `REGISTRY` 增加两条：

```python
'group_lasso': {'family': 'Group Lasso', 'implemented': True, 'backends': ['cpu'],
                'adapter': 'group_lasso.GroupLassoAdapter', 'regression': 'per_target',
                'calibration': 'native', 'deterministic_regression': True},
'pls': {'family': 'PLS', 'implemented': True, 'backends': ['cpu'],
        'adapter': 'pls.PLSAdapter', 'regression': 'per_target',
        'calibration': 'training_time_ordered', 'deterministic_regression': True},
```

分类校准：Group Lasso 用多项 logistic（原生概率）；PLS-DA 复用现有 `calibration.TimeSigmoid`（与 RBF-SVM 同一套时间序校准，避免新写校准器）。

### 1.2 Adapter 契约（必须实现的部分）

以 `ElasticNetAdapter` 为模板，逐项对齐：

```python
class GroupLassoAdapter:
    def __init__(self, *, task, preprocessor, target_adapter, training_keys, parameters,
                 seed=3060, policy=None, threads=1, backend='cpu'): ...
    def fit(self, X_train, y_train, context) -> 'self'      # 校验 context 与训练成员哈希
    def predict(self, X_predict, context) -> output          # classification_output / regression_output
    def diagnostic_artifact(self) -> dict                     # 组范数路径、选中组
    def save(self, directory)                                 # preprocessor/target/training_keys/estimators + manifest
    @classmethod
    def load(cls, directory) -> 'GroupLassoAdapter'
    def _weight_identity(self) -> str                         # 进入 model_version
```

`save` 的 manifest 字段照抄 `elastic_net.save`：`model_version`、`parameters`、`policy`、`full_fit_context`、`diagnostics`、`adapter_code_hash`、`solver_code_hash`（新增的求解器文件）、`interface_code_hash`、`files`、`content_hash`。

### 1.3 数据与预处理

不改数据层。直接复用：

- `load_dataset(market_id, task, information_set, fold_id, role, quality, store)`
- `fit_inputs` / `fit_preprocessor` → `FoldPreprocessor`（训练折内拟合，含常量列剔除、缺失指示）
- `fit_targets` → `TargetAdapter`（七目标标准化与逆变换）
- 信息集：`M`、`M+Z`、`M+Z_star` 三套同时跑，配对口径不变

**关键点**：组定义必须来自预处理后的**列名溯源**，不能用前缀猜。实现一个共享工具：

```python
def group_vector(names, specification):
    """把预处理输出列映射到 {financial, growth, prices, credit, rates, external, other}。"""
```

规则：`missing__X` 跟随 `X` 的组；`X==value` 的 one-hot 跟随 `X`；未匹配归 `other`（单独成组，不参与惩罚或单独惩罚，二选一并记录）。

---

## 2. Group Lasso 设计

### 2.1 目标函数

回归（七目标各自独立求解）：

$$
\min_{\beta_0,\beta}\ \frac{1}{2n}\sum_{i=1}^{n}\big(y_i-\beta_0-x_i^\top\beta\big)^2
+\lambda\sum_{g\in\mathcal G} w_g\|\beta_g\|_2
$$

分类（多项 logistic，K 类）：

$$
\min_{\{\beta_k\}}\ -\frac{1}{n}\sum_i \log\frac{\exp(x_i^\top\beta_{y_i})}{\sum_k \exp(x_i^\top\beta_k)}
+\lambda\sum_{g} w_g\sum_{k}\|\beta_{g,k}\|_2
$$

- 组权重 \(w_g=\sqrt{|g|}\)（组大小归一，避免 credit 的 84 列压过 prices 的 12 列）。
- 截距与 `other` 组不惩罚（`other` 通常是状态 one-hot，必须保留）。
- 分类用 `class_weight='balanced'` 选项（与 RF/CatBoost 的类别处理保持可比）。

### 2.2 求解：FISTA + 组软阈值

```python
def group_soft_threshold(v, t):
    norm = np.linalg.norm(v)
    return np.zeros_like(v) if norm <= t else (1 - t / norm) * v

def fista(X, y, groups, lam, w, n_iter=300, tol=1e-6):
    beta, z, t = np.zeros(X.shape[1]), np.zeros(X.shape[1]), 1.0
    for _ in range(n_iter):
        grad = gradient(z)                     # 平滑项梯度
        new = group_soft_threshold(z - grad / L, lam * w / L)
        t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = new + (t - 1) / t_next * (new - beta)
        if np.max(np.abs(new - beta)) < tol:
            beta = new; break
        beta, t = new, t_next
    return beta
```

- `L` 用幂迭代估计 Lipschitz 常数（`X.T @ X / n` 的最大特征值）。
- 分类：用同一 FISTA 框架，平滑项为多项交叉熵，梯度解析可得。
- 沿 `alpha` 路径 **warm start**（从大到小），并在路径上做 BIC/开发期 OOF 选择。

### 2.3 候选网格（进 B 阶段）

| 参数 | 取值 |
|---|---|
| `alpha`（λ 相对尺度） | 路径上 20 个点：`alpha_max * 10^{-k/5}`, k=0..19 |
| `l1_ratio`（组内是否再加稀疏） | `1.0`（纯组惩罚）、`0.5` |
| `group_weights` | `sqrt_size`、`equal` |
| `standardize` | `True`（列标准化，训练折统计） |
| 分类 `class_weight` | `None`、`balanced` |

候选数 ≈ 20 × 2 × 2 × 1 × 2 = 160/组，比现有家族（18–20）多，**建议先做开发期一轮粗筛**（每个参数组合只在 4 个代表性月份上评一次），再取前 8 名进入完整 12 个月搜索。这与现有 `candidate_count/finalists` 机制一致。

### 2.4 诊断输出（报告素材）

- 组范数路径图：横轴 `alpha`，纵轴每组的 \(\|\beta_g\|_2\)；
- "首次进入模型的组"顺序表；
- 每折每个种子的选中组集合，统计组选择频率（稳定性）；
- 与 CatBoost `catboost_group_importance.csv` 的组排序对照。

---

## 3. PLS 设计

### 3.1 回归

`PLSRegression(n_components=k, scale=False)`（列已在预处理器标准化）。
七目标按现有 `per_target` 约定各拟合一个模型（与 Elastic Net 一致，便于逐目标比较）。

### 3.2 分类

- one-vs-rest 训练 K 个 `PLSRegression`（目标为 0/1 指示向量）；
- 得到 K 列分数 → 复用 `TimeSigmoid`（`rules` 与 RBF-SVM 相同：13 周初始窗、26 周块、`min_oof_per_class=2`）→ 归一化概率；
- 这样与 RBF-SVM 的校准口径完全一致，避免"校准差异"污染比较。

### 3.3 候选网格

| 参数 | 取值 |
|---|---|
| `n_components` | 2, 4, 8, 16, 32 |
| `scale` | `False`（已标准化） |
| 分类 `class_weight` | `None`、`balanced`（以样本权重实现） |

候选 ≈ 5 × 2 = 10/组，成本极低，可跑满 12 个月。

### 3.4 诊断输出

- 各成分解释方差的累积曲线（X 与 Y 两侧）；
- 前两个成分的载荷（哪些宏观列负荷最大）；
- 与 RBF-SVM 的核几何诊断对照：若 PLS 前 8 个成分已能解释 90% 的 Y 方差，说明降维不是瓶颈。

---

## 4. 实验层集成

### 4.1 新增文件

```
scripts/market_state/models/group_lasso.py      # Adapter + FISTA 求解器
scripts/market_state/models/group_quality.py    # KKT / 组稀疏质量检查（对应 elastic_quality.py）
scripts/market_state/models/pls.py              # Adapter（PLS + TimeSigmoid）
config/experiments/group_lasso.yaml
config/experiments/pls.yaml
tests/test_group_lasso.py
tests/test_pls.py
```

### 4.2 配置文件

直接复制 `elastic_net.yaml`，改动：

- `model:` 换成新家族；
- `search.candidate_count` 与 `coarse_months` 按 2.3/3.3 设置；
- `search.finalists: 8`（Group Lasso）、`4`（PLS）；
- `policy.class_weight`、`convergence` 等保持与现有家族一致。

### 4.3 运行入口

```powershell
python -m scripts.market_state.experiments pipeline --model group_lasso \
  --config config/experiments/group_lasso.yaml --suite core --execute --resume \
  --cpu-workers 12 --output-root <out>
```

（`pipeline` 已按 `--model` 分发，无需新写 CLI。）

### 4.4 身份与验收

- 新家族 = 新 `experiment_code_hash` → 新 `run_id`，与既有运行完全隔离；
- 便携发行包无法重签源码回执，**建议在源码仓库运行**；若只能在本机跑，参照此前 RBF 的做法：外挂补丁 + `PATCH_PROVENANCE.json` + 独立运行说明，并在报告里标注"补丁运行"。

---

## 5. 计算预算

| 模型 | 单次拟合 | 一轮 core（24 组 × 候选 × 12 月） | 备注 |
|---|---|---|---|
| Group Lasso | 10–50 ms | 约 15–40 分钟 | FISTA 300 次迭代，322 维 |
| PLS | 5–20 ms | 约 10–20 分钟 | NIPALS |
| 两者 + 测试期 | — | 各 1–2 小时 | 可一晚上跑完 |

远低于 CatBoost（26,604 + 5,405 次、约 30 小时）。

---

## 6. 统计口径

1. 主比较仍为 `M → M+Z`、`M → M+Z_star`、`M+Z → M+Z_star`，8 周同步区块、2000 次 Bootstrap；
2. 按家族分别做 Holm（`p_holm` 不跨家族合并），并在报告中说明"探索性扩展不参与主结论"；
3. 每个新家族必须给出：逐周预测、损失、锁参、组选择频率、诊断表；
4. 报告模板沿用现有 `report.md` 结构，新增一节"组选择"（Group Lasso）与"成分解释"（PLS）。

---

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| 组定义依赖列名，one-hot/缺失指示可能漏归组 | 写单元测试：对 `M+Z` 的 579 列逐列断言所属组；`other` 组列数上限告警 |
| 组大小差异导致大组主导 | `w_g = sqrt(|g|)`，并提供 `equal` 权重做敏感性 |
| Group Lasso 分类收敛慢 | 沿 alpha 路径 warm start + 最大 300 次 FISTA + 单调性检查 |
| PLS 成分数过拟合 | 成分数只在开发期 OOF 选，测试期冻结 |
| 分类概率不可比 | 复用同一 `TimeSigmoid` 校准规则 |
| 新家族污染主结论 | 独立 run_id、独立分支、报告中明确标注 exploratory |

---

## 8. 交付物

1. 两个新家族的完整运行目录（预测、损失、锁参、诊断、表图、报告）；
2. `results/group_lasso/<run_id>/` 与 `results/pls/<run_id>/` 上传到独立结果分支；
3. 一页对照表：四家族 + 两扩展家族的 `M→M+Z` 配对差值（分类/回归 × 四市场）；
4. 结论段落：Group Lasso 是否保留了宏观组、PLS 是否改变方向。

---

## 9. 实施顺序（建议）

| 步骤 | 工作量 | 产出 |
|---|---|---|
| 1. 组映射工具 + 单元测试 | 0.5 天 | `group_vector` 与 579 列归属断言 |
| 2. Group Lasso 求解器 + KKT 检查 | 1 天 | 通过合成数据（已知组结构）恢复测试 |
| 3. Adapter + 保存加载 + 技术冒烟 | 1 天 | 单折拟合、预测、重载一致 |
| 4. PLS Adapter（复用 TimeSigmoid） | 0.5 天 | 同上 |
| 5. 配置文件 + 开发期粗筛 | 0.5 天 | 候选排名 |
| 6. 跑 A/核心套件 + 报告 | 0.5 天 | 两份 report.md |
| 7. 对照表与结论 | 0.5 天 | 报告素材 |

合计约 **4–5 个工作日**（含调试），实际计算时间不到一天。

---

## 10. 验收标准（可量化）

- 组映射测试：`M+Z` 全部列均有唯一组归属，`other` ≤ 5 列；
- Group Lasso：合成数据（3 组有效 + 2 组噪声）能恢复出有效组，AUC ≥ 0.9；
- 稀疏性：`alpha` 路径末端非零组数单调不增；
- 保存/加载：`model_version` 重算一致，预测逐元素相等（容差 1e-12）；
- 两个家族在开发期至少有一组候选完成 12 个月全部评估，无失败任务。
