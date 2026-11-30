"""Numeric CatBoost estimators and portable, checked monthly model checkpoints."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import softmax, log_softmax

from ..common import CORE, digest
from ..model_contract import (classification_output, key_hash, prediction_schema,
                              regression_output, truth_hash, validate_model_input)
from ..preprocessing import FoldPreprocessor
from ..target_adapters import RegressionTargetAdapter, TargetAdapter
from .errors import FitFailure

FAMILY = 'catboost'
VERSION = 'catboost-mlec-v1'
TECHNICAL_PURPOSE = 'CATBOOST_TECHNICAL_ONLY'
RULES = ('native', 'shrink_05', 'shrink_15', 'temp_125', 'temp_160')
STRENGTHS = (0., .25, .5, 1.)


def catboost_options(parameters, *, seed, threads, backend):
    options = {k: parameters[k] for k in ('depth', 'iterations', 'learning_rate', 'l2_leaf_reg', 'boosting_type')}
    options.update(random_seed=seed, thread_count=threads, task_type=backend.upper(), verbose=False,
                   allow_writing_files=False, use_best_model=False, bootstrap_type='Bayesian',
                   grow_policy='SymmetricTree', border_count=32)
    if backend == 'cpu':
        options['random_strength'] = parameters['random_strength']
    else:
        options['devices'] = '0'
    return options


def _pool(X, y, *, threads, baseline=None, weight=None):
    from catboost import Pool
    # Centering, scaling and missingness are handled by the shared fold factory.
    # Keep CatBoost's quantization fitted on the eligible training rows only.
    f = np.asarray(X, dtype=np.float32, order='C')
    if not np.isfinite(f).all():
        raise ValueError('CatBoost float32 input overflow')
    pool = Pool(f, label=y, baseline=baseline, weight=weight, thread_count=threads)
    pool.quantize(border_count=32)
    return pool


def classifier_pool(X, y, *, n_classes, threads, baseline=None, weight_rule=None):
    """Complete dictionary support with negligible, training-only missing-class weights."""
    y = np.asarray(y, dtype=int)
    if y.shape != (len(X),) or np.any((y < 0) | (y >= n_classes)):
        raise ValueError('CatBoost requires one legal dictionary index per row')
    if baseline is not None and (baseline.shape != (len(X), n_classes) or not np.isfinite(baseline).all()):
        raise ValueError('CatBoost baseline must contain finite logits in dictionary order')
    counts = np.bincount(y, minlength=n_classes)
    missing = np.flatnonzero(counts == 0)
    weights = None
    if weight_rule == 'SqrtBalanced' and len(missing):
        weights = np.sqrt(counts.max() / counts[y])
    if len(missing):
        # Reuse one observed row's features and optional baseline. Never use a held-out row.
        x = np.asarray(X)
        X = np.concatenate([x, np.repeat(x[[0]], len(missing), axis=0)], axis=0)
        y = np.r_[y, missing]
        weights = np.r_[np.ones(len(x)) if weights is None else weights, np.full(len(missing), 1e-6)]
        if baseline is not None:
            baseline = np.concatenate([baseline, np.repeat(baseline[[0]], len(missing), axis=0)], axis=0)
    return _pool(X, y, threads=threads, baseline=baseline, weight=weights), counts


def make_probabilities(raw, prior, rule):
    if rule == 'native':
        return softmax(raw, axis=1)
    if rule in ('shrink_05', 'shrink_15'):
        weight = {'shrink_05': .05, 'shrink_15': .15}[rule]
        return (1. - weight) * softmax(raw, axis=1) + weight * np.asarray(prior, dtype=float)
    temperature = {'temp_125': 1.25, 'temp_160': 1.6}[rule]
    return softmax(raw / temperature, axis=1)


def equivalent_logits(raw, prior, rule):
    if rule == 'native':
        return log_softmax(raw, axis=1)
    if rule in ('temp_125', 'temp_160'):
        return log_softmax(raw / {'temp_125': 1.25, 'temp_160': 1.6}[rule], axis=1)
    return np.log(make_probabilities(raw, prior, rule))


def combine_forecast(task, raw, params, prior=None, anchor=None, *, variant=None):
    if anchor is None:
        if task == 'regression':
            return raw
        return make_probabilities(raw, prior, variant or params.get('probability_rule', 'native'))
    strength = float(params.get('strength', 1.) if variant is None else variant)
    if strength == 0.:
        return anchor['values'].copy()
    if task == 'classification':
        return softmax(anchor['logits'] + strength * raw, axis=1)
    return anchor['values'] + strength * raw


class CatBoostAdapter:
    def __init__(self, *, task, preprocessor, target_adapter, training_keys, parameters, seed, policy,
                 threads=1, backend='cpu', macro_lineage=None, anchor_reference=None):
        self.task, self.preprocessor, self.target = task, preprocessor, target_adapter
        self.estimator_preprocessor = preprocessor
        self.training_keys, self.parameters, self.seed = training_keys, dict(parameters), int(seed)
        self.policy, self.threads, self.backend = policy, threads, backend
        self.macro_lineage = macro_lineage or {}
        self.anchor_reference = anchor_reference
        self.diagnostics_ = []

    def fit(self, X, y, context, *, correction=None, pool_cache=None):
        from catboost import CatBoostClassifier, CatBoostRegressor
        state = asdict(context)
        if key_hash(self.training_keys) != context.training_keys_hash:
            raise ValueError('CatBoost training keys differ from the fit context')
        if self.preprocessor.fit_context_ != {k: v for k, v in state.items() if k != 'training_target_hash'}:
            raise ValueError('CatBoost preprocessing differs from the fit context')
        self.target.check_context(context)
        validate_model_input(X, self.preprocessor.schema_, keys=self.training_keys)
        if not np.isfinite(y).all() or y.shape != (len(X),) + (() if self.task == 'classification' else (len(CORE),)):
            raise ValueError('CatBoost targets do not match the training matrix')
        if self.task == 'classification':
            labels = pd.DataFrame({'future_state_id': self.target.inverse_transform(y)})
            if truth_hash(labels) != context.training_target_hash:
                raise ValueError('CatBoost classification targets differ from the fit context')
        if (correction is None) != (self.anchor_reference is None):
            raise ValueError('CatBoost correction requires a frozen anchor')
        self.context_ = state
        self.diagnostics_ = []
        self.estimators_, self.constants_ = [], []
        self.residual_target_ = None
        self.prior_ = None
        design = catboost_options(self.parameters, seed=self.seed, threads=self.threads, backend=self.backend)
        table, train_y = X, y
        self.estimator_preprocessor = self.preprocessor
        if correction is not None:
            rows = correction['positions']
            keys = self.training_keys.iloc[rows].reset_index(drop=True)
            expected = dict(self.preprocessor.fit_context_, training_keys_hash=key_hash(keys))
            self.estimator_preprocessor = correction['preprocessor']
            if self.estimator_preprocessor.fit_context_ != expected:
                raise ValueError('Stage 2 inputs must be fitted on the same mature OOF rows as its errors')
            table = validate_model_input(correction['matrix'], self.estimator_preprocessor.schema_, keys=keys)
            train_y = y[rows]
        if self.task == 'classification':
            n_classes = len(self.target.schema_['class_ids'])
            baseline = None if correction is None else correction['baseline']
            weight_rule = self.parameters.get('auto_class_weights')
            pool_key = ('classification', weight_rule)
            if pool_cache is not None and pool_key in pool_cache:
                pool, counts = pool_cache[pool_key]
            else:
                pool, counts = classifier_pool(table, train_y, n_classes=n_classes, threads=self.threads,
                                               baseline=baseline, weight_rule=weight_rule)
                if pool_cache is not None:
                    pool_cache[pool_key] = pool, counts
            natural_counts = np.bincount(y, minlength=n_classes)
            self.prior_ = ((natural_counts + 1.) / (natural_counts.sum() + n_classes)).tolist()
            self.observed_class_counts_ = counts.tolist()
            design.update(loss_function='MultiClass', classes_count=n_classes)
            if weight_rule and np.all(counts):
                design['auto_class_weights'] = weight_rule
            estimator = self._fit(CatBoostClassifier(**design), pool, 'classification')
            np.testing.assert_array_equal(estimator.classes_, np.arange(n_classes))
            self.estimators_.append(estimator)
            self.constants_.append(None)
        else:
            if correction is not None:
                residual = correction['residual']
                residual_ctx = replace(context, training_keys_hash=key_hash(self.training_keys.iloc[correction['positions']]),
                                       training_target_hash=truth_hash(residual))
                self.residual_target_ = RegressionTargetAdapter(self.target.schema_).fit(residual, residual_ctx)
                train_y = self.residual_target_.transform(residual)
            joint = self.parameters['architecture'] == 'multi'
            targets = [('MultiRMSE', train_y, 'multi')] if joint else [
                ('RMSE', train_y[:, j], name) for j, name in enumerate(CORE)]
            for objective, values, name in targets:
                constant = bool(np.all(values == values[0]))
                self.constants_.append(values[0].tolist() if constant else None)
                if constant:
                    self.estimators_.append(None)
                    continue
                pool_key = ('regression', name)
                if pool_cache is not None and pool_key in pool_cache:
                    pool = pool_cache[pool_key]
                else:
                    pool = _pool(table, values, threads=self.threads)
                    if pool_cache is not None:
                        pool_cache[pool_key] = pool
                self.estimators_.append(self._fit(CatBoostRegressor(loss_function=objective, **design), pool, name))
        self.correction_evidence_ = None if correction is None else correction['evidence']
        self.weights_version_ = digest(dict(context=state, preprocessing=self.estimator_preprocessor.schema_['schema_version'],
            target=self.target.adapter_version_, parameters=self.structural_parameters(), backend=self.backend,
            library=self.library(), seed=self.seed, anchor=self.anchor_reference,
            correction=self.correction_evidence_, constants=self.constants_,
            trees=[self._tree_fingerprint(m) for m in self.estimators_]))
        self.model_version_ = self.version_for(self.weights_version_, self.parameters)
        return self

    def _fit(self, estimator, pool, name):
        from catboost import CatBoostError
        started = perf_counter()
        audit = dict(target=name, component='estimator', phase='final', attempt=1, warnings=[])
        self.diagnostics_.append(audit)
        try:
            estimator.fit(pool)
        except CatBoostError as error:
            audit.update(status='FAILED', error=str(error), elapsed_seconds=perf_counter() - started)
            raise FitFailure(str(error), self.diagnostics_) from error
        audit.update(status='SUCCEEDED', trees=estimator.tree_count_, elapsed_seconds=perf_counter() - started)
        return estimator

    @staticmethod
    def _tree_fingerprint(model):
        if model is None:
            return None
        splits = [model._get_tree_splits(index, None) for index in range(model.tree_count_)]
        return digest([model.get_borders(), splits, model.get_tree_leaf_counts().tolist(),
                       model.get_leaf_values().tolist(), model.get_scale_and_bias()])

    @staticmethod
    def library():
        from catboost import __version__
        return __version__

    def structural_parameters(self):
        return {k: v for k, v in self.parameters.items() if k not in ('probability_rule', 'strength', 'positive_strength', 'selected')}

    @staticmethod
    def version_for(weights, params):
        return digest(dict(weights=weights, rule=params.get('probability_rule', 'native'),
                           strength=params.get('strength'), positive_strength=params.get('positive_strength')))

    def forecast(self, X):
        n = len(X)
        width = len(self.target.schema_['class_ids']) if self.task == 'classification' else len(CORE)
        if not n:
            return np.empty((0, width))
        feature_values = np.asarray(X, dtype=np.float32, order='C')
        if not np.isfinite(feature_values).all():
            raise ValueError('CatBoost float32 input overflow')
        parts = [np.asarray(m.predict(feature_values, prediction_type='RawFormulaVal', thread_count=self.threads))
                 if m is not None else np.tile(c, (n, 1)) for m, c in zip(self.estimators_, self.constants_)]
        raw = np.column_stack(parts)
        if raw.shape != (n, width) or not np.isfinite(raw).all():
            raise ValueError('CatBoost did not return finite values with the registered output shape')
        if self.task == 'classification':
            return raw
        return (self.residual_target_ or self.target).inverse_transform(raw).to_numpy()

    def predict(self, X, context, *, anchor=None):
        schema = self.estimator_preprocessor.schema_
        validate_model_input(X, schema, keys=context.keys)
        if context.preprocessing_version != schema['schema_version']:
            raise ValueError('CatBoost prediction preprocessing version differs from its estimator')
        if (self.anchor_reference is None) != (anchor is None):
            raise ValueError('CatBoost prediction requires exactly the registered frozen anchor')
        if (context.model_id, context.model_version) != (FAMILY, self.model_version_):
            raise ValueError('CatBoost prediction context has a different model identity')
        return output_frame(self.task, self.forecast(X), context, self.target.schema_, self.parameters,
                            self.prior_, anchor)

    def diagnostic_artifact(self):
        columns = self.estimator_preprocessor.schema_['output_columns']
        by_feature = np.zeros(len(columns))
        for model in self.estimators_:
            if model is not None:
                by_feature += np.asarray(model.get_feature_importance(type='PredictionValuesChange',
                                                                      thread_count=self.threads))
        groups = {}
        by_column = {}
        for name, importance in zip(columns, by_feature / len(self.estimators_)):
            feature = name.removesuffix('__is_missing').removesuffix('__missing')
            group = self.macro_lineage.get(feature, 'market_or_missing_indicator')
            groups[group] = groups.get(group, 0.) + float(importance)
            if importance:
                by_column[name] = float(importance)
        return dict(features=len(columns), importance_by_group=groups, used_features=by_column,
                    primary_trees=sum(m.tree_count_ for m in self.estimators_ if m is not None),
                    observed_class_counts=getattr(self, 'observed_class_counts_', None))

    def save(self, directory):
        from ..experiments.artifacts import atomic_json, file_manifest
        from . import capabilities
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        with TemporaryDirectory() as staging:
            p = Path(staging)
            self.preprocessor.save(p / 'inputs')
            if self.anchor_reference is not None:
                self.estimator_preprocessor.save(p / 'correction_inputs')
            self.target.save(p / 'target.json')
            if self.residual_target_ is not None:
                self.residual_target_.save(p / 'residual_target.json')
            atomic_json(p / 'output.schema.json', prediction_schema(self.task, self.target.schema_))
            for j, model in enumerate(self.estimators_):
                if model is not None:
                    model.save_model(str(p / f'{j}.cbm'))
            atomic_json(p / 'checkpoint.json', dict(version=VERSION, library=self.library(), task=self.task,
                parameters=self.parameters, seed=self.seed, backend=self.backend, policy=self.policy,
                threads=self.threads, prior=self.prior_, constants=self.constants_, context=self.context_,
                macro_lineage=self.macro_lineage, weight_version=self.weights_version_,
                model_version=self.model_version_, anchor=self.anchor_reference, correction=self.correction_evidence_,
                capabilities=asdict(capabilities(FAMILY, self.task)),
                checkpoint=2 if self.anchor_reference is not None else 1, files=file_manifest(p)))
            with ZipFile(root / 'model.zip', 'w') as out:
                for path in sorted(p.rglob('*')):
                    if path.is_file():
                        out.write(path, path.relative_to(p).as_posix())

    @classmethod
    def load(cls, directory):
        from catboost import CatBoostClassifier, CatBoostRegressor
        from ..experiments.artifacts import check_files, read_json
        with TemporaryDirectory() as staging, ZipFile(Path(directory) / 'model.zip') as src:
            p = Path(staging)
            for name in src.namelist():
                if not (p / name).resolve().is_relative_to(p.resolve()):
                    raise ValueError('Invalid model checkpoint path')
            src.extractall(p)
            record = read_json(p / 'checkpoint.json')
            check_files(p, record['files'])
            if record['version'] != VERSION or record['library'] != cls.library():
                raise ValueError('CatBoost checkpoint version mismatch')
            pre = FoldPreprocessor.load(p / 'inputs')
            target = TargetAdapter.load(p / 'target.json', context=record['context'])
            model = cls(task=record['task'], preprocessor=pre, target_adapter=target,
                        training_keys=None, parameters=record['parameters'], seed=record['seed'],
                        policy=record['policy'], threads=record['threads'], backend=record['backend'],
                        macro_lineage=record['macro_lineage'], anchor_reference=record['anchor'])
            model.prior_, model.constants_, model.context_ = record['prior'], record['constants'], record['context']
            model.model_version_, model.weights_version_ = record['model_version'], record['weight_version']
            if model.version_for(model.weights_version_, model.parameters) != model.model_version_:
                raise ValueError('CatBoost checkpoint weight/parameter identity mismatch')
            model.correction_evidence_ = record['correction']
            if record['anchor'] is not None:
                model.estimator_preprocessor = FoldPreprocessor.load(p / 'correction_inputs')
                if model.estimator_preprocessor.fit_context_['training_keys_hash'] != record['correction']['oof_keys_hash']:
                    raise ValueError('Loaded correction preprocessing has a different OOF cohort')
            rp = p / 'residual_target.json'
            model.residual_target_ = TargetAdapter.load(rp) if rp.exists() else None
            factory = CatBoostClassifier if model.task == 'classification' else CatBoostRegressor
            model.estimators_ = [factory().load_model(str(p / f'{j}.cbm')) if c is None else None
                                 for j, c in enumerate(model.constants_)]
            return model


def output_frame(task, raw, context, schema, params, prior, anchor, *, variant=None):
    values = combine_forecast(task, raw, params, prior, anchor, variant=variant)
    if task == 'classification':
        ids = np.asarray(schema['class_ids'])
        return classification_output(context, ids[values.argmax(axis=1)], values, schema)
    return regression_output(context, pd.DataFrame(values, columns=CORE), schema)
