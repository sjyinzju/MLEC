"""Reports for A joint learning and B corrections on the same as-of weeks."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import CORE, KEY, ROOT, digest
from ..framework import paired_losses
from ..models.catboost_model import CatBoostAdapter, TECHNICAL_PURPOSE
from ..release import file_hash
from .artifacts import atomic_parquet, read_json
from .catboost_runtime import variant_scores
from .forest_reporting import baseline_intervals, group_perturbation_table, probability_metrics
from .reports import increment_tables
from .scoring import holm

MAIN = {'classification': 'log_loss', 'regression': 'five_dimension_squared'}


def _paired(table, left, right, *, keys, stage, schema):
    market, task, seed = keys
    metrics = {'log_loss': 'loss', 'brier': 'brier'} if task == 'classification' else {
        'five_dimension_squared': 'loss', 'five_dimension_absolute': 'absolute_five_dimension',
        **{'squared_' + dim: 'squared_' + dim for dim in schema['dimensions']},
        **{'mae_' + c: 'absolute_error_' + c for c in CORE}}
    rows = []
    for name, column in metrics.items():
        a, b = [table[v].assign(loss=table[v][column]) for v in (left, right)]
        result = paired_losses(a, b, task=task, schema=schema)
        meta = dict(family='catboost', market_id=market, task=task, mode='staged_correction', kind='mechanism',
                    left=left, right=right, metric=name, stage=stage)
        rows.append(result[KEY + ['loss_M', 'loss_MZ', 'loss_difference']].assign(
            **meta, seed=seed, comparison_id=digest(meta)[:24],
            left_model_version=result.model_version_M, right_model_version=result.model_version_MZ,
            left_fit_id=result.fit_id_M, right_fit_id=result.fit_id_MZ))
    return rows


def _b_comparisons(root, stage, variants, schema, config):
    execution = config['catboost_execution']
    joint = None
    if stage == 'test':
        path = Path(execution['anchor_path'])
        binding = execution['anchor_identity']
        report = read_json(path / 'test/report_manifest.json')
        if (file_hash(path / 'selection.lock.json') != binding['selection_lock_sha256']
                or file_hash(path / 'test/selection/assignments.json') != binding['assignments_sha256']
                or report['run_id'] != binding['run_id'] or report['lock_hash'] != binding['selection_lock_sha256']
                or report['metrics_sha256']['selected_scores.parquet']
                    != file_hash(path / 'test/metrics/selected_scores.parquet')):
            raise RuntimeError('Route A scored reference changed after its selected checkpoint binding')
        matched = pd.read_parquet(path / 'test/metrics/selected_scores.parquet')
        matched = matched[matched.family.eq('catboost') & matched['mode'].eq('retuned_core')]
        joint = {key: frame for key, frame in matched.groupby(['market_id', 'task', 'seed'])}
    compared = []
    for key, evidence in variants.groupby(['market_id', 'task', 'seed']):
        comparisons = {}
        for (variant, info), frame in evidence.groupby(['variant', 'information_set']):
            frame = frame.sort_values(KEY).reset_index(drop=True)
            if variant == 'anchor':
                if 'anchor_M' in comparisons:
                    anchor = comparisons['anchor_M']
                    pd.testing.assert_frame_equal(anchor[KEY + ['model_version', 'loss']],
                                                  frame[KEY + ['model_version', 'loss']], check_exact=True)
                else:
                    comparisons['anchor_M'] = frame
            else:
                comparisons[f'{variant}_{info}'] = frame
        if joint is not None:
            for info, frame in joint[key].groupby('information_set'):
                comparisons['joint_' + info] = frame.sort_values(KEY).reset_index(drop=True)
            pd.testing.assert_series_equal(comparisons['anchor_M'].loss, comparisons['joint_M'].loss,
                                           check_exact=True, check_names=False)
        definitions = [('anchor_M', f'{v}_{info}') for v in ('correction', 'positive')
                       for info in ('M', 'M+Z', 'M+Z_star')]
        definitions += [(f'{v}_{a}', f'{v}_{b}') for v in ('correction', 'positive')
                        for a, b in (('M', 'M+Z'), ('M', 'M+Z_star'), ('M+Z', 'M+Z_star'))]
        if joint is not None:
            definitions += [(f'joint_{i}', f'{v}_{i}') for v in ('correction', 'positive')
                            for i in ('M', 'M+Z', 'M+Z_star')]
        for left, right in definitions:
            compared.extend(_paired(comparisons, left, right, keys=key, stage=stage, schema=schema))
    pairs = pd.concat(compared, ignore_index=True)
    _, intervals, averaged = increment_tables(pairs, config)
    intervals['holm_status'] = 'MECHANISM_EXTENSION'
    intervals['effect_interpretation'] = intervals.effect_interpretation.replace({
        'LOWER_LOSS_WITH_MACRO': 'LOWER_LOSS_ON_RIGHT', 'HIGHER_LOSS_WITH_MACRO': 'HIGHER_LOSS_ON_RIGHT'})
    atomic_parquet(root / stage / 'losses/catboost_mechanism_pairs.parquet', pairs)
    atomic_parquet(root / stage / 'losses/catboost_mechanism_seed_average.parquet', averaged)
    return intervals


def _cross_family(increment, scores, stage, config):
    path = ROOT / 'reports/model_build/catboost/prior_model_reference.csv'
    if config['purpose'] != 'RESEARCH' or not path.is_file():
        return {}
    current = increment[increment['mode'].eq('retuned_core') & increment.year.eq('all')
        & increment.block_weeks.eq(8) & increment.left.eq('M') & increment.right.eq('M+Z')]
    current = current[current.apply(lambda x: x.metric == MAIN[x.task], axis=1)].copy()
    current['study_stage'] = 'C' if stage == 'test' else 'B'
    reference = pd.read_csv(path)
    keys = ['market_id', 'task', 'metric', 'study_stage']
    result = current[keys + ['mean', 'lower', 'upper', 'n', 'relative_improvement', 'p_one_sided']].merge(
        reference, on=keys, how='inner', validate='one_to_many')
    means = scores[scores.family.eq('catboost') & scores['mode'].eq('retuned_core')].pivot_table(
        index=['market_id', 'task'], columns='information_set', values='loss').rename(
            columns={'M': 'catboost_loss_M', 'M+Z': 'catboost_loss_MZ', 'M+Z_star': 'catboost_loss_Zstar'})
    result = result.merge(means.reset_index(), on=['market_id', 'task'], validate='many_to_one')
    result['same_scoring_week_count'] = result.n.eq(result.prior_n)
    result['catboost_minus_reference_gain'] = result['mean'] - result.prior_gain
    result['pairing_status'] = 'WITHIN_FAMILY_PAIRED_CROSS_FAMILY_DESCRIPTIVE'
    result['holm_p'] = np.nan
    if stage == 'test':
        rows = result[result.market_id.eq(config['statistics']['primary_market'])
                      & result.task.eq('classification') & result.same_scoring_week_count]
        priors = rows.set_index('prior_family')
        expected = set(config['statistics']['holm_families']) - {'catboost'}
        if expected.issubset(priors.index) and priors.loc[sorted(expected), 'prior_p_one_sided'].notna().all():
            p = priors.loc[sorted(expected), 'prior_p_one_sided'].to_dict()
            p['catboost'] = float(rows.p_one_sided.iloc[0])
            adjusted = holm(list(p.values()))
            result.loc[rows.index, 'holm_p'] = adjusted[list(p).index('catboost')]
            return {'catboost_cross_family_reference': result,
                    'catboost_primary_holm': pd.DataFrame([dict(family=name, p=value, p_holm=float(q))
                                                          for (name, value), q in zip(p.items(), adjusted)])}
    return {'catboost_cross_family_reference': result}


def _stability(root):
    rows = []
    for group in read_json(root / 'development/selection/search.json').values():
        for candidate in group['full_review']:
            rows.append(dict(market_id=group['market_id'], task=group['task'], information_set=group['information_set'],
                candidate_id=candidate['candidate_id'], selected=candidate['candidate_id'] == group['winner']['candidate_id'],
                valid=candidate['valid'], mean_loss=candidate['score'], loss_seed_std=candidate.get('seed_loss_std'),
                probability_rule=candidate['parameters'].get('probability_rule'),
                correction_strength=candidate['parameters'].get('strength'),
                positive_strength=candidate['parameters'].get('positive_strength'),
                **{'loss_seed_' + seed: value for seed, value in candidate.get('selected_scores_by_seed', {}).items()}))
    return pd.DataFrame(rows)


def catboost_tables(root, stage, assignments, scores, schema, config, increment):
    from .reports import GROUP
    route = config['catboost_execution']['route']
    by_task = {key: frame for key, frame in scores.groupby('task_id', sort=False)}
    predictions, prob_frames, shifts, features, macro_features, variants, strengths = [], [], [], [], [], [], []
    for assignment in assignments:
        i = assignment['identity']
        path = root / assignment['artifact']
        meta = {k: i[k] for k in ['family', 'task', 'mode', 'seed', 'fold_id']}
        predictions.append(pd.read_parquet(path / 'predictions.parquet').assign(**meta, task_id=assignment['task_id']))
        if i['family'] != 'catboost':
            continue
        meta.update(information_set=i['information_set'])
        score = by_task.get(assignment['task_id'])
        if (path / 'probability_evidence.parquet').is_file():
            prob_frames.append(pd.read_parquet(path / 'probability_evidence.parquet').assign(**meta))
        if (path / 'perturbed_losses.parquet').is_file():
            shifts.append(pd.read_parquet(path / 'perturbed_losses.parquet').assign(**meta))
        context = read_json(path / 'context.json')
        if (path / 'catboost_diagnostics.json').is_file():
            detail = read_json(path / 'catboost_diagnostics.json')
            for group, value in detail['importance_by_group'].items():
                features.append(dict(meta, market_id=i['market_id'], group=group, importance=value,
                                     input_features=detail['features'], trained_trees=detail['primary_trees']))
            for name, value in detail['used_features'].items():
                if name.startswith(('macro__', 'interaction__')):
                    macro_features.append(dict(meta, market_id=i['market_id'], feature=name, importance=value))
        if route != 'B':
            continue
        p = i['parameters']
        strengths.append(dict(meta, market_id=i['market_id'], strength=p['strength'], positive_strength=p['positive_strength'],
            residual_rows=context['catboost_correction']['rows'], checkpoint_1=context['catboost_correction']['checkpoint_1']['model_version']))
        if score is None:
            continue
        frame = pd.read_parquet(path / 'catboost_forecasts.parquet')
        for kind, strength in (('anchor', 0.), ('positive', p['positive_strength'])):
            result = variant_scores(frame, score, i['task'], schema, context['fixed_scale'], p, strength)
            if kind == 'anchor':
                version = context['catboost_correction']['checkpoint_1']['model_version']
            else:
                version = CatBoostAdapter.version_for(context['catboost_weights_version'], dict(p, strength=strength))
            if p['strength'] == strength:
                np.testing.assert_array_equal(score.loss.to_numpy(), result.loss.to_numpy())
            variants.append(result.assign(variant=kind, model_version=version))
        variants.append(score.assign(variant='correction'))
    total, by_class = [], []
    if prob_frames:
        probability = pd.concat(prob_frames, ignore_index=True)
        atomic_parquet(root / stage / 'metrics/catboost_probability_evidence.parquet', probability)
        kinds = [('native', 'native_state_prob_'), ('final', 'predicted_state_prob_'), ('history', 'train_history_prob_')]
        if route == 'B':
            kinds.append(('anchor', 'anchor_state_prob_'))
        for values, part in probability.groupby(GROUP):
            meta = dict(zip(GROUP, values))
            for source, prefix in kinds:
                row, classes = probability_metrics(part, schema, prefix)
                total.append(dict(meta, probability_source=source, **row))
                by_class.extend(dict(meta, probability_source=source, **r) for r in classes)
    atomic_parquet(root / stage / 'metrics/catboost_predictions.parquet', pd.concat(predictions, ignore_index=True))
    tables = dict(catboost_probability_quality=pd.DataFrame(total), catboost_probability_by_class=pd.DataFrame(by_class),
        catboost_baseline_pairs=baseline_intervals(scores, config, stage), catboost_selection_stability=_stability(root))
    if features:
        tables['catboost_group_importance'] = pd.DataFrame(features)
        tables['catboost_macro_features_used'] = pd.DataFrame(macro_features)
    if shifts:
        tables['catboost_group_perturbation'] = group_perturbation_table(shifts)
    if route == 'B':
        if stage == 'test':
            route_a = Path(config['catboost_execution']['anchor_path'])
            a_report = read_json(route_a / 'test/report_manifest.json')
            names = {'core_classification': 'catboost_joint_classification',
                     'core_regression': 'catboost_joint_regression',
                     'catboost_cross_family_reference': 'catboost_cross_family_reference',
                     'catboost_primary_holm': 'catboost_primary_holm'}
            for name, local in names.items():
                if name in a_report['tables']:
                    path = route_a / 'tables' / (name + '.csv')
                    if file_hash(path) != a_report['table_sha256'][name]:
                        raise RuntimeError('Route A report table changed: ' + name)
                    tables[local] = pd.read_csv(path)
        table = pd.DataFrame(strengths)
        tables['catboost_correction_strengths'] = table
        tables['catboost_zero_strength_rate'] = table.assign(zero=table.strength.eq(0.)).groupby(
            ['market_id', 'task', 'information_set'], as_index=False).zero.agg(['mean', 'size'])
        evidence = pd.concat(variants, ignore_index=True)
        atomic_parquet(root / stage / 'metrics/catboost_correction_variants.parquet', evidence)
        tables['catboost_mechanism_comparisons'] = _b_comparisons(root, stage, evidence, schema, config)
    else:
        tables.update(_cross_family(increment, scores, stage, config))
    return tables


def catboost_report(manifest, stage, config, increment, tables):
    route = config['catboost_execution']['route']
    acceptance = manifest['purpose'] == TECHNICAL_PURPOSE
    title = '# CatBoost 联合学习与分阶段增量比较' if route == 'B' else '# CatBoost 联合学习'
    period = '开发期隔离技术验收' if acceptance else ('历史测试 C' if stage == 'test' else '开发 B')
    lines = [title, '', f'运行 {manifest["run_id"]}，路线 {route}，阶段 {period}。', '',
             '正式设计使用原四市场的周度未来 20 个交易日。区间基于同周差值，正值表示右侧损失较低。'
             '主区块 8 周，另保留 4 周和 12 周、年度结果和单侧检验。历史 C 期在早期实验中已经查看。', '',
             '技术验收只覆盖固定开发子样本。' if acceptance else '选参、概率处理及预警工作点使用各自开发数据。', '',
             '## 配对主损失', '']
    data = tables['catboost_mechanism_comparisons'] if route == 'B' else increment
    primary = data[data.year.eq('all') & data.block_weeks.eq(8)]
    primary = primary[primary.apply(lambda x: x.metric == MAIN[x.task], axis=1)]
    if route == 'B':
        primary = primary[~primary.right.str.startswith('positive_')]
    else:
        primary = primary[primary['mode'].eq('retuned_core')]
    for row in primary.itertuples():
        lines.append(f'- {row.market_id} {row.task}，{row.left} → {row.right}，{row.n} 周，'
                     f'{row.mean:+.6f} [{row.lower:+.6f}, {row.upper:+.6f}]。')
    lines.extend(['', '## 核心表', ''])
    labels = {
        'catboost_joint_classification': 'A 路线三信息集分类成绩',
        'catboost_joint_regression': 'A 路线三信息集回归成绩',
        'core_classification': '三状态分类与朴素基准', 'core_regression': '七项原单位回归与五维损失',
        'warning_value': '开发期锁定的预警工作点及检出', 'catboost_probability_quality': '原生、最终及历史概率质量',
        'catboost_probability_by_class': '逐类支持、排序与极端概率',
        'catboost_selection_stability': '入围种子损失', 'catboost_baseline_pairs': '朴素基准配对区间',
        'macro_increment': '三组同口径配对增益与敏感性',
        'catboost_group_importance': '五组宏观重要性', 'catboost_macro_features_used': '进入树的宏观及交互列',
        'catboost_group_perturbation': '月内和 13 周宏观扰动', 'catboost_zero_strength_rate': '零强度比例',
        'catboost_mechanism_comparisons': '金融锚点、三种修正及正强度对照',
        'catboost_cross_family_reference': '历史模型描述性对照', 'catboost_primary_holm': '非线性主检验 Holm 校正'}
    for name, label in labels.items():
        if name in tables:
            lines.append(f'- [{label}](tables/{name}.csv)')
    if route == 'B':
        source = config['catboost_execution']['anchor_identity']['run_id']
        lines.extend(['', f'A 的运行 {source}。逐月冻结 M 权重。B 的训练误差由固定参数的严格时间折外预测构造。'
                      '机制比较与主协议的直接联合估计并列呈现。两路线 C 在同周重算。'])
    lines.extend(['', '宏观分裂和扰动变化描述模型依赖。实际预测贡献来自配对样本外损失。', ''])
    return lines
