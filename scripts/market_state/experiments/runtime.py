"""Read-only preflight and monthly execution through the existing model contract."""
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
import importlib.metadata
import platform
import shutil
import sys
import tempfile
import time
import numpy as np
import pandas as pd
from ..common import ROOT, OUT, CORE, KEY, digest
from ..framework import DataStore, load_dataset, information_view, target_view
from ..model_contract import (CONTRACT_VERSION, DIMENSIONS, fit_inputs, restrict_inputs, transform_inputs, fit_context,
    prediction_context, classification_output, regression_output, key_hash, truth_hash, validate_output)
from ..target_adapters import fit_targets, evaluation_scale
from ..interface_acceptance import assert_interface_accepted
from ..release import file_hash, code_hash
from ..models import require_model, create_model, REGISTRY
from ..models.errors import fit_counts
from ..models.random_forest import RandomForestAdapter, forest_probability_version, shrink_probabilities
from ..models.training import TrainingPartitions
from .artifacts import atomic_json, atomic_parquet, read_json, staging, file_manifest, check_files
from .config import RF_INFORMATION, portable_config, candidates, seeds, scope, search_information, parameter_reference
from .scoring import score_predictions
from .warnings import risk_definition, warning_data
from .scheduling import worker_count, process_usage
from ..preprocessing import input_diagnostics

EXPERIMENT_VERSION = 'experiment-runtime-v2'


def experiment_code_hash():
    paths = sorted(p for name in ['models', 'experiments'] for p in (ROOT / 'scripts/market_state' / name).rglob('*.py'))
    paths += [ROOT / name for name in ('requirements-experiments.txt', 'requirements-research.txt', 'requirements-catboost.txt')]
    return digest({p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths})


def environment(model=None, backend='cpu'):
    versions = {}
    requirements = []
    names = ['requirements-research.txt', 'requirements-experiments.txt']
    if model == 'catboost':
        names.append('requirements-catboost.txt')
    for name in names:
        for line in (ROOT / name).read_text(encoding='utf8').splitlines():
            if '==' in line and not line.startswith('#'):
                requirements.append(line.strip())
    for item in requirements:
        name, expected = item.split('==')
        installed = importlib.metadata.version(name)
        if installed != expected:
            raise RuntimeError(f'Dependency {name} must be {expected}; found {installed}')
        versions[name] = installed
    return dict(python=sys.version, platform=platform.platform(), packages=versions, backend=backend)


def versions(config, store):
    result = dict(runtime_version=EXPERIMENT_VERSION, contract_version=CONTRACT_VERSION,
        data_version=store.data_version, feature_version=store.spec['feature_version'],
        target_version=store.spec['target_version'], dictionary_version=store.spec['label_version'],
        original_seal_hash=file_hash(store.root / 'release/seal.json'), interface_code_hash=code_hash(),
        experiment_code_hash=experiment_code_hash(),
        protocol_hash=file_hash(ROOT / 'docs/MLEC_research_protocol.md'),
        experiment_plan_hash=file_hash(ROOT / 'docs/MLEC_experiment_plan.md'),
        config_hash=digest(portable_config(config)))
    if 'rbf_design' in config:
        result.update(rbf_geometry_version=config['rbf_design']['version'],
            rbf_study=config['rbf_design']['study'],
            rbf_design_document_hash=file_hash(ROOT / 'docs/rbf_macro_learning_20261125.md'))
    if config['model'] in ('random_forest', 'catboost'):
        result['z_star_manifest_sha256'] = file_hash(store.root / 'release/z_star/manifest.json')
    if config['model'] == 'random_forest':
        result['forest_design_document_hash'] = file_hash(ROOT / 'docs/random_forest_zstar.md')
    if config['model'] == 'catboost':
        result.update(catboost_design_document_hash=file_hash(ROOT / 'docs/catboost.md'),
                      catboost_route=config['catboost_execution']['route'])
    return result


def fold_lists(store):
    task_config = read_json(store.root / 'data_task_config.json')
    if set(task_config['markets']) != set(store.spec['by_market']) or set(task_config['information_sets']) != set(getattr(store, 'base_spec', store.spec)['sets']) or not {'classification', 'regression'} <= set(task_config['targets']):
        raise ValueError('Data task configuration differs from the sealed research matrix')
    plans = store.get('time_splits').sort_values('fold_id')
    development = plans.loc[plans.period.eq('validation'), 'fold_id'].tolist()
    test = plans.loc[plans.period.eq('test'), 'fold_id'].tolist()
    if development != [f'{y}-{m:02}' for y in range(2020, 2023) for m in range(1, 13)]:
        raise ValueError('Development folds differ from the research protocol')
    if not test or test[0] != '2023-01':
        raise ValueError('Test must start in January 2023')
    return development, test


def calibration_plans(config, store):
    if config['model'] != 'rbf_svm':
        return []
    cache_key = digest(dict(rules=config['calibration'], markets=config['markets'], quality=config['quality']))
    if not hasattr(store, '_calibration_plans'):
        store._calibration_plans = {}
    if cache_key not in store._calibration_plans:
        development, test = fold_lists(store)
        records = []
        for market in config['markets']:
            for fold in development + test:
                train = load_dataset(market_id=market, information_set='M+Z', task='classification',
                    fold_id=fold, role='train', quality=config['quality'], store=store)
                plan = TrainingPartitions(train).validate_plan(config['calibration'])
                records.append(dict(market_id=market, fold_id=fold, training_keys_hash=key_hash(train.keys),
                    class_count=len(train.target_schema['class_ids']),
                    internal_svc_fits=sum(b['status'] == 'ACCEPTED' for b in plan),
                    sigmoid_fits=len(train.target_schema['class_ids']), final_svc_fits=1, blocks=plan))
        store._calibration_plans[cache_key] = records
    return store._calibration_plans[cache_key]


def preview(config, store, suite):
    comparisons = scope(config, store, suite)
    development, test = fold_lists(store)
    search = config['search']
    weighted = 'rbf_design' in config
    forest = config['model'] == 'random_forest'
    searches = search_information(config, store, suite)
    coarse = [m for m in development if int(m[-2:]) in search['coarse_months']]
    configurations = [dict(model=config['model'], market_id=m, task=t, mode=mode, information_set=info,
        parameter_source=parameter_reference(mode) if weighted or forest else
            ('independent_M_or_MZ_development_winner' if mode == 'retuned_core' else 'MZ_development_winner'),
        seeds=seeds(config, t), development_months=len(development), test_months=len(test),
        estimators_per_month=7 if t == 'regression' and (
            REGISTRY[config['model']]['regression'] == 'per_target' or
            config.get('forest_design', {}).get('regression') == 'independent') else 1)
        for m in config['markets'] for t in config['tasks'] for mode, info in comparisons]
    budget = []
    time_plans = calibration_plans(config, store)
    fit_expansion = []
    for t in config['tasks']:
        groups = len(config['markets']) * (len(searches) if forest else 2)
        per_month = sum(len(candidates(config, t, info)) for info in searches)
        candidate_months = len(config['markets']) * per_month * len(coarse) + groups * search['finalists'] * (len(development) - len(coarse))
        selected_logical = len(config['markets']) * len(comparisons) * len(seeds(config, t))
        # Core seed 3060 winners and complete MZ fixed-mode references reuse actual fits.
        selected_b = selected_logical * len(development) - groups * len(development)
        selected_c = selected_logical * len(test)
        if forest:
            candidate_months += groups * search['finalists'] * (len(seeds(config, t)) - 1) * len(development)
            only_new_fixed = len(config['markets']) * (len(RF_INFORMATION) - 1) * len(seeds(config, t))
            selected_b = only_new_fixed * len(development)
            selected_c -= len(config['markets']) * len(seeds(config, t)) * len(test)
        elif weighted:
            selected_b = selected_logical * len(development)  # Includes composite per-target models.
        elif suite == 'full' or forest:
            shared = len(config['markets']) * len(seeds(config, t))
            selected_b -= shared * len(development)
            selected_c -= shared * len(test)
        outer = candidate_months + selected_b + selected_c
        factor = next(row['estimators_per_month'] for row in configurations if row['task'] == t)
        inner, calibration_calls = 0, 0
        if t == 'classification' and time_plans:
            for row in time_plans:
                f = row['fold_id']
                candidate_outer = (per_month if f in coarse else 2 * search['finalists']) if f in development else 0
                selected_outer = len(comparisons) * len(seeds(config, t)) - (2 if f in development else 0)
                if weighted:
                    selected_outer = len(comparisons) * len(seeds(config, t))
                elif suite == 'full':
                    selected_outer -= len(seeds(config, t))
                physical_outer = candidate_outer + selected_outer
                inner += physical_outer * row['internal_svc_fits']
                calibration_calls += physical_outer * row['sigmoid_fits']
                fit_expansion.append(dict(market_id=row['market_id'], fold_id=f,
                    candidate_monthly_fits_upper=candidate_outer, selected_new_monthly_fits_upper=selected_outer,
                    internal_svc_per_fit=row['internal_svc_fits'], final_svc_per_fit=1,
                    sigmoid_per_fit=row['sigmoid_fits'], internal_svc_fits_upper=physical_outer * row['internal_svc_fits'],
                    final_svc_fits_upper=physical_outer, sigmoid_fits_upper=physical_outer * row['sigmoid_fits']))
        estimator_calls = outer * factor + inner
        budget.append(dict(task=t, coarse_months=len(coarse), development_months=len(development), test_months=len(test),
            candidate_monthly_fits_upper=candidate_months, selected_development_new_fits_upper=selected_b,
            test_monthly_fits_upper=selected_c, estimator_fit_calls_upper=estimator_calls,
            internal_svc_fit_calls_upper=inner, final_svc_fit_calls_upper=outer if t == 'classification' and time_plans else 0,
            svr_fit_calls_upper=outer * factor if t == 'regression' and config['model'] == 'rbf_svm' else 0,
            estimator_calls_including_convergence_retries_upper=estimator_calls * (1 + config['policy']['convergence_retries']),
            estimator_calls_including_all_retries_upper=estimator_calls * (1 + config['policy']['convergence_retries']) * config['policy']['task_attempts'],
            calibration_fits=calibration_calls,
            calibration_calls_including_all_retries_upper=calibration_calls * config['policy']['task_attempts'],
            total_fit_calls_including_all_retries_upper=(estimator_calls * (1 + config['policy']['convergence_retries']) + calibration_calls) * config['policy']['task_attempts'],
            note='Upper bound; selected M may also share full parameters. Seeds are not independent samples.'))
    return dict(status='PLANNED', model=config['model'], suite=suite, versions=versions(config, store),
        core_configurations=len(config['markets']) * len(config['tasks']) * (len(RF_INFORMATION) if forest else 2), selected_configurations=len(configurations), information_sets=list(store.spec['sets']),
        configurations=configurations, budgets=budget, calibration_plans=time_plans, calibration_fit_expansion=fit_expansion,
        candidates={t: ({info: candidates(config, t, info) for info in searches} if weighted else
            candidates(config, t)) for t in config['tasks']},
        candidate_monthly_tasks=[dict(market_id=m, task=t, information_set=i, fold_id=f,
            candidate_id=c['candidate_id'], parameters=c['parameters'], seed=search['screening_seed'])
            for m in config['markets'] for t in config['tasks'] for i in searches
            for c in candidates(config, t, i) for f in coarse],
        extensions=config['extensions'], supervised_fit_calls=0, calibration_fit_calls=0)


def preflight(config, store, suite, *, check_environment=True):
    require_model(config['model'], config['backend'])
    if config.get('feature_extension'):
        assert_interface_accepted(data_root=store.root, feature_extension=config['feature_extension'])
    else:
        assert_interface_accepted(data_root=store.root)
    tests = read_json(ROOT / 'reports/market_state/model_io/test_results.json')
    from .portable import validate_source_receipt
    from ..models.catboost_model import TECHNICAL_PURPOSE
    source_tests_current = True
    try:
        validate_source_receipt(tests)
    except RuntimeError:
        if config['purpose'] != TECHNICAL_PURPOSE:
            raise
        source_tests_current = False  # Isolated development runs cannot issue a source acceptance receipt.
    scope(config, store, suite)
    development, test = fold_lists(store)
    env = environment(config['model'], config['backend']) if check_environment else {'purpose': 'ARTIFICIAL_TEST_ONLY'}
    if check_environment and config['backend'] == 'gpu':
        from catboost.utils import get_gpu_device_count
        if get_gpu_device_count() < 1:
            raise RuntimeError('CatBoost GPU profile cannot access CUDA device 0')
    output = Path(config['output_root']).resolve()
    if output.is_relative_to(store.root.resolve()):
        raise ValueError('Results cannot be written inside the read-only data root')
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.mlec-write-check-', dir=output) as temporary:
        (Path(temporary) / 'write_check').write_bytes(b'mlec')
    if shutil.disk_usage(output).free < config['resources']['minimum_free_gb'] * 1024 ** 3:
        raise RuntimeError('Insufficient free output space')
    support = []
    widest = 'M+Z_star' if config['model'] in ('random_forest', 'catboost') else 'M+Z'
    # Every outer TRAIN cohort is checked; test scores never enter preflight decisions.
    for market in config['markets']:
        for fold in development + test:
            train = load_dataset(market_id=market, information_set='M+Z', task='classification',
                fold_id=fold, role='train', quality=config['quality'], store=store)
            count = train.y.future_state_id.value_counts()
            missing = len(count) < len(train.target_schema['class_ids'])
            if not len(count) or (config['model'] != 'catboost' and
                    (len(count) < 2 or (config['policy']['missing_class'] == 'error' and missing))):
                raise ValueError('Insufficient class support in outer train: ' + market + ' ' + fold)
            support.append(dict(market_id=market, fold_id=fold, rows=len(train.keys),
                training_keys_hash=key_hash(train.keys), counts={str(int(k)): int(v) for k, v in count.items()}))
            if fold in [development[0], test[0], test[-1]]:
                broad = (train if widest == 'M+Z' else load_dataset(market_id=market, information_set=widest,
                    fold_id=fold, role='train', quality=config['quality'], store=store))
                pre = fit_inputs(broad)
                m = information_view(broad, 'M', store=store)
                if config['model'] == 'catboost':
                    from ..model_contract import validate_pair
                    validate_pair(train, broad)
                    validate_pair(m, train)
                    pd.testing.assert_frame_equal(m.X_market, train.X_market, check_exact=True)
                restricted = restrict_inputs(pre, m)
                direct = fit_inputs(m)
                np.testing.assert_array_equal(transform_inputs(restricted, m), transform_inputs(direct, m))
                reg = target_view(train, 'regression', store=store)
                target = fit_targets(reg)
                fit_targets(train)
                np.testing.assert_allclose(target.inverse_transform(target.transform(reg.y)), reg.y, rtol=1e-12, atol=1e-24)
                pred = load_dataset(market_id=market, information_set=widest, fold_id=fold,
                    role='prediction', quality=config['quality'], store=store)
                transform_inputs(pre, pred)
    return dict(status='PREFLIGHT_PASSED', environment=env, versions=versions(config, store),
        calibration_plans=calibration_plans(config, store),
        train_class_support=support, risk_definition=risk_definition(store, config),
        resources=dict(config['resources'], resolved_cpu_workers=worker_count(config)),
        fixed_scales={m: evaluation_scale(market_id=m, store=store) for m in config['markets']},
        supervised_fit_calls=0, calibration_fit_calls=0, smoke_runs=0,
        source_full_pytest_verified=source_tests_current)


class MonthlyExecutor:
    def __init__(self, config, store, identity, *, run_root=None):
        self.config, self.store, self.identity = config, store, identity
        self.cache = OrderedDict()
        self.oof_cache = OrderedDict()
        self.macro_lineage = {c: g for g, columns in store.spec['groups'].items() for c in columns}
        self.cache_stats = dict(context_hits=0, context_misses=0, matrix_hits=0, matrix_misses=0)
        self.last_diagnostics = []
        self.risk = risk_definition(store, config)
        self.scales = {m: evaluation_scale(market_id=m, store=store) for m in config['markets']}
        self.catboost = None
        if config['model'] == 'catboost':
            from .catboost_runtime import CatBoostRuntime
            self.catboost = CatBoostRuntime(self, run_root)

    def prepare(self, task):
        i = task['identity']
        info = i['information_set']
        base = 'M+Z_star' if info.startswith('M+Z_star') or info == 'Z_star' else 'M+Z'
        key = (i['market_id'], i['task'], i['fold_id'], base, self.config['quality'], digest(self.identity))
        if key not in self.cache:
            train = load_dataset(market_id=i['market_id'], task=i['task'], information_set=base,
                fold_id=i['fold_id'], role='train', quality=self.config['quality'], store=self.store)
            pre, target = fit_inputs(train), fit_targets(train)
            pred = load_dataset(market_id=i['market_id'], task=i['task'], information_set=base,
                fold_id=i['fold_id'], role='prediction', quality=self.config['quality'], store=self.store)
            self.cache[key] = dict(full=(train, pre, target, pred), views={}, matrices={}, truth={})
            self.cache_stats['context_misses'] += 1
            if len(self.cache) > self.config['resources']['transform_cache_entries']:
                self.cache.popitem(last=False)
        else:
            self.cache_stats['context_hits'] += 1
        self.cache.move_to_end(key)
        entry = self.cache[key]
        if info not in entry['views']:
            full_train, full_pre, target, full_prediction = entry['full']
            train = information_view(full_train, info, store=self.store)
            pre = restrict_inputs(full_pre, train)
            pred = information_view(full_prediction, info, store=self.store)
            entry['views'][info] = train, pre, target, pred
        return entry['views'][info]

    def matrices(self, task):
        if task['identity'].get('versions', self.identity) != self.identity:
            raise ValueError('Matrix cache task version mismatch')
        train, pre, target, pred = self.prepare(task)
        entry = next(reversed(self.cache.values()))
        info = task['identity']['information_set']
        if info not in entry['matrices']:
            entry['matrices'][info] = transform_inputs(pre, train), transform_inputs(pre, pred)
            self.cache_stats['matrix_misses'] += 1
        else:
            self.cache_stats['matrix_hits'] += 1
        return train, pre, target, pred, *entry['matrices'][info]

    @staticmethod
    def _forest_screening_artifact(identity, destination):
        if (identity['family'], identity['task'], identity['stage']) != ('random_forest', 'classification', 'development'):
            return None
        if not identity['parameters'].get('probability_alpha') or identity['mode'] not in (
                'retuned_core', 'fixed_m_params', 'replay_smoke'):
            return None
        physical = {key: value for key, value in identity.items() if key != 'mode'}
        physical['parameters'] = {k: v for k, v in identity['parameters'].items() if k != 'probability_alpha'}
        source = destination.parent / digest(physical)
        if not source.exists():
            return None
        record = read_json(source / 'artifact.json')
        if record['identity'] != physical:
            raise RuntimeError('Forest estimator replay source has a different fit identity')
        check_files(source, record['files'])
        return source

    def __call__(self, task, destination, *, save_package):
        i = task['identity']
        start = time.perf_counter()
        self.last_diagnostics = []
        train, pre, target, pred, X, Xp = self.matrices(task)
        context = fit_context(train)
        model_id = i['family']
        weighted = model_id == 'rbf_svm' and 'geometry_version' in i['parameters']
        forest = model_id == 'random_forest'
        cat = model_id == 'catboost'
        compact = cat and i['mode'] == 'search'
        cat_result = None
        sensitivity_requested = (forest and (i['stage'] == 'test' or i['mode'] == 'SMOKE_ONLY')
                                 or cat and i['stage'] == 'test' and i['mode'] == 'retuned_core')
        probability = None
        perturbed = None
        forest_weights = None
        replay = self._forest_screening_artifact(i, destination)
        if model_id.startswith('naive_'):
            model = None
            model_version = digest(dict(family=model_id, context=asdict(context), parameters=i['parameters']))
            ctx = prediction_context(pred, pre, target, model_id=model_id, model_version=model_version, input_matrix=Xp)
            if i['task'] == 'classification':
                ids = target.schema_['class_ids']
                if model_id == 'naive_history':
                    alpha = self.config['baselines']['history_dirichlet_alpha']
                    counts = train.y.future_state_id.value_counts().reindex(ids, fill_value=0).to_numpy() + alpha
                    p = np.tile(counts / counts.sum(), (len(pred.keys), 1))
                else:
                    p = pred.X[['current_state_prob_' + str(c) for c in ids]].to_numpy(float)
                output = classification_output(ctx, np.asarray(ids)[p.argmax(axis=1)], p, target.schema_)
            else:
                if model_id == 'naive_train_mean':
                    values = pd.DataFrame(np.tile(train.y[CORE].mean().to_numpy(), (len(pred.keys), 1)), columns=CORE)
                else:
                    values = pred.X[['market__' + c + '_20d' for c in CORE]].copy()
                    values.columns = CORE
                output = regression_output(ctx, values.reset_index(drop=True), target.schema_)
            diagnostics = []
        elif cat:
            cat_result = self.catboost.forecast(i, destination, save_package, train, pre, target, pred, X, Xp)
            model, ctx, output = (cat_result[k] for k in ('model', 'context', 'output'))
            diagnostics = [] if model is None else model.diagnostics_
            self.last_diagnostics = diagnostics
            probability = cat_result['probability'] if not compact else None
            atomic_parquet(destination / 'catboost_forecasts.parquet', cat_result['frame'])
        elif replay is not None:
            source = read_json(replay / 'context.json')
            if source['fit'] != asdict(context) or source['prediction_keys'] != key_hash(pred.keys):
                raise RuntimeError('Forest estimator replay source does not match current training and prediction rows')
            forest_weights = source['forest_weights_version']
            alpha = float(i['parameters']['probability_alpha'])
            model_version = forest_probability_version(forest_weights, alpha)
            ctx = prediction_context(pred, pre, target, model_id=model_id, model_version=model_version, input_matrix=Xp)
            ids = target.schema_['class_ids']
            probability = pd.read_parquet(replay / 'probability_evidence.parquet').drop(
                columns=['observed_state_id', 'observed_label_available_at'])
            if not probability[KEY].equals(pred.keys):
                raise RuntimeError('Forest replay probability rows differ from current prediction keys')
            native = probability[['native_state_prob_' + str(c) for c in ids]].to_numpy()
            prior = probability[['train_history_prob_' + str(c) for c in ids]].to_numpy()
            p = shrink_probabilities(native, prior, alpha)
            output = classification_output(ctx, np.asarray(ids)[p.argmax(axis=1)], p, target.schema_)
            probability[['predicted_state_prob_' + str(c) for c in ids]] = p
            probability['probability_alpha'] = alpha
            diagnostics = []
            model = None
            atomic_json(destination / 'forest_diagnostics.json', read_json(replay / 'forest_diagnostics.json'))
            if save_package:
                model_source = RandomForestAdapter.load(replay / 'model_package')
                model_source.set_probability_alpha(alpha)
                pd.testing.assert_frame_equal(model_source.predict(Xp, ctx), output, check_exact=True)
                model_source.save(destination / 'model_package')
        else:
            service = None
            if model_id == 'rbf_svm' and i['task'] == 'classification':
                entry = next(reversed(self.cache.values()))
                services = entry.setdefault('training_services', OrderedDict())
                if i['information_set'] not in services:
                    services[i['information_set']] = TrainingPartitions(train)
                    if len(services)>2:
                        services.popitem(last=False)
                services.move_to_end(i['information_set'])
                service = services[i['information_set']]
            extra = dict(solver=self.config['solver'], calibration=self.config['calibration'],
                training_service=service) if model_id == 'rbf_svm' else {}
            if weighted:
                extra.update(macro_lineage=self.macro_lineage, oof_cache=self.oof_cache)
            elif forest:
                enhanced = self.store.spec.get('z_star_groups', {})
                lineage = {c: g for g, columns in enhanced.items() for c in columns}
                extra.update(macro_lineage={**self.macro_lineage, **lineage})
            model = create_model(model_id, task=i['task'], preprocessor=pre, target_adapter=target,
                training_keys=train.keys, parameters=i['parameters'], seed=i['seed'], policy=self.config['policy'],
                threads=self.config['resources']['threads_per_task'], **extra)
            model.fit(X, target.transform(train.y), context)
            self.last_diagnostics = model.diagnostics_
            if forest:
                forest_weights = model.forest_weights_version_
            ctx = prediction_context(pred, pre, target, model_id=model_id, model_version=model.model_version_, input_matrix=Xp)
            output = model.predict(Xp, ctx)
            if weighted:
                probability = model.probability_evidence(Xp, pred.keys)
                if i['stage'] == 'development' and i['information_set'] == 'M+Z' and i['parameters']['macro_weight'] > 0 and i['parameters']['representation'] != 'clock':
                    from .rbf_diagnostics import permute_validation
                    block_policy = self.config['rbf_design']['perturbation']
                    shifted = permute_validation(Xp, pred.keys, self.macro_lineage, **block_policy)
                    if shifted is not None:
                        xp_shifted, date_reference = shifted
                        perturbed = (model.predict(xp_shifted, ctx), date_reference)
            elif forest and i['task'] == 'classification':
                probability = model.probability_evidence(Xp, output, key_columns=KEY)
            diagnostics = model.diagnostics_
        validate_output(output, ctx, task=i['task'], schema=target.schema_)
        # Output is committed to staging before the first read of this month's Y.
        atomic_parquet(destination / 'predictions.parquet', output)
        truths = next(reversed(self.cache.values()))['truth']
        from ..models.catboost_model import TECHNICAL_PURPOSE
        score_role = 'validation' if i['stage'] == 'development' or i['purpose'] == TECHNICAL_PURPOSE else 'test'
        truth_key = (i['information_set'], score_role)
        if truth_key not in truths:
            truths[truth_key] = load_dataset(market_id=i['market_id'], task=i['task'], information_set=i['information_set'],
                fold_id=i['fold_id'], role=score_role,
                quality=self.config['quality'], store=self.store)
        truth = truths[truth_key]
        scores = score_predictions(output, ctx, truth, task=i['task'], fixed_scale=self.scales[i['market_id']])
        atomic_parquet(destination / 'losses.parquet', scores)
        if probability is not None:
            outer_truth = truth.keys.assign(observed_state_id=truth.y.future_state_id, observed_label_available_at=truth.metadata.label_available_at)
            probability = probability.merge(outer_truth, on=KEY, how='left', validate='one_to_one')
            atomic_parquet(destination / 'probability_evidence.parquet', probability)
        if perturbed is not None:
            output_shifted, date_reference = perturbed
            shifted_scores = score_predictions(output_shifted, ctx, truth, task=i['task'], fixed_scale=self.scales[i['market_id']])
            paired = scores[KEY + ['loss']].merge(shifted_scores[KEY + ['loss']], on=KEY, validate='one_to_one', suffixes=('_real', '_perturbed'))
            atomic_parquet(destination / 'perturbed_losses.parquet', paired.merge(date_reference, on=KEY, validate='one_to_one'))
        if sensitivity_requested:
            from .forest_diagnostics import earlier_macro_rows, forest_perturbation_losses
            prior = None
            if len(pred.X_macro.columns):
                entry = next(reversed(self.cache.values()))
                donors = entry.setdefault('forest_perturbation_donors', {})
                if i['information_set'] not in donors:
                    donors[i['information_set']] = earlier_macro_rows(pred, self.store, i['task'])
                prior = donors[i['information_set']]
            sensitivity = forest_perturbation_losses(model, pred, ctx, truth, scores,
                fixed_scale=self.scales[i['market_id']], interactions=self.store.spec.get('z_star_interactions', []),
                prior=prior, predict=cat_result['predict'] if cat else None)
            if sensitivity is not None:
                atomic_parquet(destination / 'perturbed_losses.parquet', sensitivity)
        if compact:
            (destination / 'predictions.parquet').unlink()
        else:
            warning = warning_data(scores, pred, self.store, self.risk, i['task'])
            atomic_parquet(destination / 'warning.parquet', warning)
        if model is not None and not compact:
            if cat:
                atomic_json(destination / 'catboost_diagnostics.json', model.diagnostic_artifact())
            elif hasattr(model, 'diagnostic_artifact'):
                detail = model.diagnostic_artifact(X, Xp, full_kernel=save_package) if weighted else model.diagnostic_artifact()
                if forest and i['task'] == 'regression' and i['mode'] == 'development_probe':
                    residuals = model.regression_values(X).to_numpy() - train.y[CORE].to_numpy()
                    rmse = np.sqrt(np.mean(residuals ** 2, axis=0))
                    fixed = np.asarray(self.scales[i['market_id']]['scale'])
                    scaled = dict(zip(CORE, (rmse / fixed) ** 2))
                    detail['train_rmse'] = dict(zip(CORE, rmse))
                    detail['train_five_dimension_squared'] = float(np.mean([
                        np.mean([scaled[c] for c in columns]) for columns in DIMENSIONS.values()]))
                atomic_json(destination / ('forest_diagnostics.json' if forest else 'kernel_diagnostics.json'), detail)
            if hasattr(model, 'coefficients'):
                model.coefficients().to_csv(destination / 'coefficients.csv', index=False)
            if hasattr(model, 'dual_certificates'):
                certificate = model.dual_certificates()
                if len(certificate):
                    atomic_parquet(destination / 'solver_certificates.parquet', certificate)
            if save_package:
                model.save(destination / 'model_package')
        atomic_json(destination / 'context.json', dict(fit=asdict(context),
            prediction={k: v for k, v in asdict(ctx).items() if k != 'keys'},
            prediction_keys=key_hash(pred.keys), scoring_keys=key_hash(truth.keys), scoring_truth=truth_hash(truth.y),
            schema=target.schema_, fixed_scale=self.scales[i['market_id']],
            expected_predictions=len(pred.keys), actual_predictions=len(output), mature_rows=len(scores),
            unscored_rows=len(output) - len(scores), scoring_status='SCORED' if len(scores) else 'NO_MATURE_SCORE_ROWS',
            elapsed_seconds=time.perf_counter() - start, diagnostics=diagnostics,
            input_diagnostics=dict(train=input_diagnostics(X), prediction=input_diagnostics(Xp)),
            cache_statistics=dict(self.cache_stats),
            **(dict(forest_weights_version=forest_weights,
                    replayed_forest_fit_id=replay.name if replay else None) if forest else {}),
            **(cat_result['details'] if cat else {}),
            **fit_counts(diagnostics), purpose=i['purpose']))
        return dict(predictions=len(output), mature_rows=len(scores), elapsed_seconds=time.perf_counter() - start,
            process_usage=process_usage(), cache_statistics=dict(self.cache_stats),
            **fit_counts(diagnostics), diagnostics=diagnostics)
