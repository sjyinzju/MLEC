"""Regression guards for CatBoost contracts and the shared forest report parser."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.market_state.common import ROOT
from scripts.market_state.experiments.artifacts import read_json, atomic_json
from scripts.market_state.experiments.catboost_config import CONFIG_PATH, INFORMATION, configure
from scripts.market_state.experiments.config import candidates, validate_config
from scripts.market_state.experiments import forest_reporting
from scripts.market_state.models.catboost_model import combine_forecast, equivalent_logits, make_probabilities
from scipy.special import softmax


def test_catboost_search_spaces_legal_dated_cohort_controls_and_distinct_fit_identity():
    base = read_json(CONFIG_PATH)
    for route, budget in [('A', 20), ('B', 6)]:
        c = validate_config(configure(base, route=route, architecture='independent',
                            anchor_path=ROOT, anchor_identity={'plan': True}))
        for task in c['tasks']:
            rows = candidates(c, task, INFORMATION[0])
            assert all(candidates(c, task, info) == rows for info in INFORMATION)
            assert len(rows) == budget
            assert len({row['parameters']['learning_rate'] for row in rows}) >= 2
        assert c['search']['coarse_months'] == list(range(1, 13))
        assert c['search']['stability_seeds'] == [3060, 3061, 3062]


def test_catboost_zero_strength_and_equivalent_logits():
    raw = np.array([[2., -1.3, .42], [-1., .3, 1.2]])
    prior = np.array([.23, .12, .65])
    for rule in ('native', 'shrink_05', 'temp_125'):
        p = make_probabilities(raw, prior, rule)
        logits = equivalent_logits(raw, prior, rule)
        np.testing.assert_allclose(softmax(logits, axis=1), p, rtol=1e-15)
        estimated = combine_forecast('classification', -raw, {}, anchor=dict(values=p, logits=logits), variant=0.)
        np.testing.assert_array_equal(estimated, p)
    y = np.array([[1., 5e-13]])
    np.testing.assert_array_equal(combine_forecast('regression', -y, {'strength': 0.}, anchor={'values': y}), y)


def test_forest_report_keeps_perturbations_out_of_probability_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(forest_reporting, 'baseline_intervals', lambda *a: pd.DataFrame())
    monkeypatch.setattr(forest_reporting, 'selection_stability', lambda *a: pd.DataFrame())
    monkeypatch.setattr(forest_reporting, 'ROOT', tmp_path)
    p = tmp_path / 'fit'
    p.mkdir()
    records = dict(split_counts_by_group={'growth': 2}, total_input_features=2, actual_features_per_split=2,
        n_trees=1, macro_split_count=2, tree_depth_quantiles_0_25_50_75_100=[2] * 5,
        leaf_distinct_rows_quantiles_0_25_50_75_100=[3] * 5, input_feature_counts_by_group={'growth': 2})
    atomic_json(p / 'forest_diagnostics.json', records)
    dates = pd.date_range('2021-01-01', periods=3, freq='W-FRI')
    pd.DataFrame(dict(asof_date=dates, group='growth', perturbation='monthly_rotation',
        loss_real=[.4, .3, .2], loss_perturbed=[.8, .4, .3])).to_parquet(p / 'perturbed_losses.parquet')
    prob = pd.DataFrame(dict(asof_date=dates, observed_state_id=[0, 1, 2], median_tree_leaf_distinct_rows=3))
    values = [[.6, .3, .1], [.2, .5, .3], [.2, .2, .6]]
    for prefix in ('native_state_prob_', 'predicted_state_prob_', 'train_history_prob_'):
        prob[[prefix + str(i) for i in range(3)]] = values
    prob.to_parquet(p / 'probability_evidence.parquet')
    ident = dict(family='random_forest', market_id='000985.SH', fold_id='2021-01',
                 task='classification', information_set='M+Z', mode='retuned_core', seed=3060)
    result = forest_reporting.forest_tables(tmp_path, 'test', [dict(identity=ident, artifact='fit')],
                  pd.DataFrame(), {'class_ids': [0, 1, 2]}, {'model': 'random_forest'}, pd.DataFrame())
    assert set(result['forest_probability_quality'].probability_source) == {'native', 'stabilized', 'history'}
    assert len(result['forest_probability_by_class']) == 9
    assert len(result['forest_group_perturbation']) == 1
    assert result['forest_group_perturbation']['size'].iloc[0] == 3
