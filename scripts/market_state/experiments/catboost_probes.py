"""Explicit bounded numerical, development and known-signal CatBoost experiments."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import softmax

from ..common import CORE
from ..evaluation import multiclass_losses
from ..model_contract import DIMENSIONS, fit_context, prediction_context
from ..models.catboost_model import (RULES, CatBoostAdapter, _pool, catboost_options, classifier_pool,
                                     combine_forecast, equivalent_logits)
from .catboost_config import DEVELOPMENT_PROBE, INFORMATION, PROBE_MARKETS, configure, probe_parameters
from .runtime import MonthlyExecutor, versions
from .scoring import score_predictions
from ..framework import load_dataset


def _raw(model, X):
    return model.predict(np.asarray(X, dtype=np.float32, order='C'), prediction_type='RawFormulaVal', thread_count=1)


def _fit_small(x, y, task, params, *, seed=3060, backend='cpu', baseline=None):
    from catboost import CatBoostClassifier, CatBoostRegressor
    kw = catboost_options(params, seed=seed, threads=1, backend=backend)
    if task == 'classification':
        pool, counts = classifier_pool(x, y, n_classes=3, threads=1, baseline=baseline)
        return CatBoostClassifier(loss_function='MultiClass', classes_count=3, **kw).fit(pool)
    objective = 'MultiRMSE' if y.ndim == 2 else 'RMSE'
    return CatBoostRegressor(loss_function=objective, **kw).fit(_pool(x, y, threads=1))


def numeric_probe():
    """Verify fit-baseline and predict-Pool semantics on the pinned local library."""
    from catboost import Pool
    from catboost.utils import get_gpu_device_count
    rng = np.random.default_rng(6204)
    X = rng.normal(size=(144, 5))
    labels = np.arange(len(X)) % 3
    base = rng.uniform(-.7, .7, (len(X), 3))
    params = dict(probe_parameters('classification'), iterations=11)
    rows = []
    for boost in ('Plain', 'Ordered'):
        p = dict(params, boosting_type=boost)
        for name, y in [('all', labels), ('missing_middle_class', np.where(labels == 1, 2, labels)),
                        ('single_observed_class', np.full(len(X), 2))]:
            m = _fit_small(X, y, 'classification', p, baseline=base)
            raw = _raw(m, X)
            native = m.predict_proba(X.astype('float32'), thread_count=1)
            with_baseline = m.predict(Pool(X.astype('float32'), baseline=base, thread_count=1),
                                      prediction_type='RawFormulaVal', thread_count=1)
            np.testing.assert_array_equal(m.classes_, [0, 1, 2])
            np.testing.assert_allclose(native, softmax(raw, axis=1), rtol=0, atol=1e-15)
            # CatBoost applies an inference Pool baseline itself. The adapter uses raw arrays and adds it once.
            np.testing.assert_allclose(with_baseline, raw + base, rtol=0, atol=4e-8)
            changed = _fit_small(X, y, 'classification', p, baseline=-base)
            if np.allclose(_raw(changed, X), raw):
                raise RuntimeError('Sample-dependent baseline did not alter the fitted trees')
            rows.append(dict(boosting_type=boost, class_case=name, classes=m.classes_.tolist(),
                             raw_native_max_abs=float(np.max(np.abs(native - softmax(raw, axis=1)))),
                             inference_pool_error=float(np.max(np.abs(with_baseline - (raw + base))))))
    gpu = dict(device_count=get_gpu_device_count(), status='UNAVAILABLE', seconds=None)
    if gpu['device_count']:
        started = perf_counter()
        for task, y in [('classification', labels), ('regression', X[:, 0]), ('regression', X[:, :3])]:
            _fit_small(X, y, task, params, backend='gpu', baseline=base if task == 'classification' else None)
        gpu.update(status='PASSED_PLAIN_MULTICLASS_BASELINE_RMSE_MULTIRMSE', seconds=perf_counter() - started)
    return dict(version=CatBoostAdapter.library(), checks=rows, gpu=gpu)


SYNTHETIC_RULES = dict(direct=(.88, .94), interaction=(.91, .96), weak=(.995, .995))


def synthetic_controls():
    """Preregistered direct, conditional and weak signals with independent scrambled controls."""
    rng = np.random.default_rng(768123)
    n = 2900
    fm = rng.uniform(-1, 1, (n, 4))
    z = rng.uniform(-1, 1, (n, 3))
    noisy = rng.normal(0, .29, n)
    finance = 1.2 * fm[:, 0] + .65 * (fm[:, 1] > .05) - .2 * fm[:, 2]
    signals = {'direct': .9 * np.sign(z[:, 0] - .1),
               'interaction': 1.2 * np.sign(z[:, 0] - .1) * (fm[:, 1] > -.12),
               'weak': .30 * np.sign(z[:, 0] - .1)}
    split = 2200
    starts = [850, 1120, 1390, 1660, 1930]
    shuffled = np.r_[rng.permutation(split), split + rng.permutation(n - split)]
    real = np.column_stack([fm, z])
    null = np.column_stack([fm, z[shuffled]])
    random_u = rng.random(n)
    results = []
    anchor_p = dict(probe_parameters('classification'), iterations=130, learning_rate=.07, l2_leaf_reg=5)
    rich_p = dict(anchor_p, depth=4, iterations=170)
    correction_p = dict(anchor_p, depth=3, iterations=110)
    for scenario, signal in signals.items():
        for task in ('classification', 'regression'):
            latent = finance + signal
            y = latent + noisy
            if task == 'classification':
                p = softmax(np.column_stack([-1.8 * (latent - .17), np.zeros(n) + .85,
                                             1.8 * (latent - .17)]), axis=1)
                y = np.minimum((random_u[:, None] > p.cumsum(axis=1)).sum(axis=1), 2)
            cutoff = split - 4

            def forecast(model, matrix):
                raw = _raw(model, matrix)
                return softmax(raw, axis=1) if task == 'classification' else raw

            def loss(values):
                if task == 'classification':
                    return float(multiclass_losses(y[split:], values, [0, 1, 2]).log_loss.mean())
                return float(np.mean((y[split:] - values) ** 2))

            financial = _fit_small(fm[:cutoff], y[:cutoff], task, anchor_p)
            base_raw = _raw(financial, fm[split:])
            base = dict(values=forecast(financial, fm[split:]))
            if task == 'classification':
                base['logits'] = equivalent_logits(base_raw, None, 'native')
            rows, errors = [], []
            for start, end in zip(starts, starts[1:] + [cutoff]):
                past = _fit_small(fm[:start-4], y[:start-4], task, anchor_p)
                val = _raw(past, fm[start:end])
                errors.append(val if task == 'classification' else y[start:end] - val)
                rows.extend(range(start, end))
            err = np.concatenate(errors)
            joint, staged = {}, {}
            for name, X in [('M', fm), ('M+macro', real), ('M+scrambled', null)]:
                m = _fit_small(X[:cutoff], y[:cutoff], task, rich_p)
                joint[name] = loss(forecast(m, X[split:]))
                labels = y[rows] if task == 'classification' else err
                fitted = _fit_small(X[rows], labels, task, correction_p,
                                    baseline=err if task == 'classification' else None)
                raw = _raw(fitted, X[split:])
                final = combine_forecast(task, raw, dict(strength=.75), anchor=base)
                zero = combine_forecast(task, raw, dict(strength=0.), anchor=base)
                np.testing.assert_array_equal(zero, base['values'])
                staged[name] = loss(final)
            baseline = loss(base['values'])
            joint_gate, staged_gate = SYNTHETIC_RULES[scenario]
            naive = (np.tile(np.bincount(y[:cutoff], minlength=3) / cutoff, (len(y)-split, 1))
                     if task == 'classification' else np.full(len(y)-split, np.mean(y[:cutoff])))
            passed = (baseline < loss(naive) and joint['M+macro'] < joint_gate * min(joint['M'], joint['M+scrambled'])
                      and staged['M+macro'] < staged_gate * min(baseline, staged['M'], staged['M+scrambled']))
            results.append(dict(scenario=scenario, task=task, rows=n-split, frozen_anchor=baseline,
                                naive_history=loss(naive), joint=joint, staged=staged, zero_exact=True,
                                threshold_joint=joint_gate, threshold_staged=staged_gate, passed=bool(passed)))
    return results


def development_probe(base, store):
    config = configure(base, route='A', architecture='multi')
    owner = MonthlyExecutor(config, store, versions(config, store))
    rows, classes = [], []
    for market in PROBE_MARKETS:
        for info in INFORMATION:
            for task in ('regression', 'classification'):
                for fold in DEVELOPMENT_PROBE:
                    identity = dict(task=task, market_id=market, information_set=info, fold_id=fold)
                    train, pre, target, pred, X, Xp = owner.matrices(dict(identity=identity))
                    truth = load_dataset(**identity, role='validation', quality=config['quality'], store=store)
                    shapes = [('multi', 'Plain', None), ('independent', 'Plain', None)] if task == 'regression' else [
                        ('multi', 'Plain', None), ('multi', 'Ordered', None), ('multi', 'Plain', 'SqrtBalanced')]
                    for architecture, boosting, weight in shapes:
                        params = probe_parameters(task, architecture, boosting)
                        if weight is not None:
                            params['auto_class_weights'] = weight
                        model = CatBoostAdapter(task=task, preprocessor=pre, target_adapter=target,
                            training_keys=train.keys, parameters=params, seed=3060, policy=config['policy'])
                        started = perf_counter()
                        model.fit(X, target.transform(train.y), fit_context(train))
                        ctx = prediction_context(pred, pre, target, model_id='catboost',
                                                 model_version=model.model_version_, input_matrix=Xp)
                        output = model.predict(Xp, ctx)
                        scores = score_predictions(output, ctx, truth, task=task, fixed_scale=owner.scales[market])
                        time = perf_counter() - started
                        meta = dict(**identity, architecture=architecture, boosting=boosting,
                                    class_weight=weight or 'natural',
                                    observations=len(scores), loss=float(scores.loss.mean()),
                                    fit_calls=len(model.diagnostics_), elapsed_seconds=time)
                        if task == 'regression':
                            rows.append(dict(meta, **{'original_mse_' + c: float(scores['squared_error_' + c].mean()) for c in CORE},
                                **{'dimension_mse_' + d: float(scores['squared_' + d].mean()) for d in DIMENSIONS}))
                        else:
                            raw = model.forecast(Xp)
                            ix = pd.Series(np.arange(len(pred.keys)), index=pred.keys.asof_date).loc[truth.keys.asof_date].to_numpy()
                            for rule in RULES:
                                p = combine_forecast(task, raw, params, model.prior_, variant=rule)[ix]
                                losses = multiclass_losses(truth.y.future_state_id, p, target.schema_['class_ids'])
                                chosen = p[np.arange(len(p)), target.transform(truth.y)]
                                classes.append(dict(meta, rule=rule, log_loss=float(losses.log_loss.mean()),
                                    brier=float(losses.brier.mean()), true_probability_min=float(chosen.min()),
                                    log_floor_hits=int((chosen <= 1e-15).sum()),
                                    near_boundary=int(((p < .001) | (p > .999)).sum())))
    regression = pd.DataFrame(rows)
    # Weighted by dated observations within market/information; each group has equal influence.
    groups = regression.assign(total=lambda f: f.loss * f.observations).groupby(
        ['market_id', 'information_set', 'architecture'])[['total', 'observations']].sum()
    comparison = (groups.total / groups.observations).unstack('architecture').reset_index()
    means = comparison[['multi', 'independent']].mean()
    architecture = 'independent' if means.independent < means.multi else 'multi'
    return dict(architecture=architecture, loss_means=means.to_dict(),
                regression=regression, paired_architecture=comparison, classification=pd.DataFrame(classes))


def _bench_job(job):
    x, y, task, params, seed = job
    started = perf_counter()
    _fit_small(x, y, task, params, seed=seed)
    return perf_counter() - started


def throughput(base, store):
    cfg = configure(base, route='A', architecture='multi')
    owner = MonthlyExecutor(cfg, store, versions(cfg, store))
    jobs = []
    for task in ('classification', 'regression'):
        for info in INFORMATION:
            ident = dict(task=task, market_id=PROBE_MARKETS[0], information_set=info, fold_id=DEVELOPMENT_PROBE[-1])
            train, _, target, _, x, _ = owner.matrices(dict(identity=ident))
            y = target.transform(train.y)
            if task == 'regression':
                y = y[:, 0].copy()  # Separately observe the cost of a single RMSE estimator.
            for depth, n_trees in [(2, 100), (4, 300)]:
                params = dict(probe_parameters(task), depth=depth, iterations=n_trees)
                jobs.append((x.to_numpy(dtype='float32'), y, task, params, 3060))
    records = []
    for workers in (1, 2, 4):
        started = perf_counter()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            list(pool.map(_bench_job, jobs))
            warm = perf_counter()
            durations = list(pool.map(_bench_job, jobs))
            elapsed = perf_counter() - warm
        records.append(dict(workers=workers, model_threads=1, estimators=len(jobs), warm_wall_seconds=elapsed,
            cold_wall_seconds=warm - started, warm_estimators_per_second=len(jobs) / elapsed,
            cold_estimators_per_second=len(jobs) / (warm - started), mean_single_call_seconds=float(np.mean(durations)),
            classification_mean_seconds=float(np.mean(durations[:len(jobs)//2])),
            rmse_mean_seconds=float(np.mean(durations[len(jobs)//2:]))))
    return records
