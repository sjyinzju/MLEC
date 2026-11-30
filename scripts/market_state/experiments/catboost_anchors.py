"""Frozen Route A checkpoints and fixed-rule, time-forward financial predictions."""
from collections import OrderedDict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import CORE, KEY, digest
from ..framework import information_view, load_dataset
from ..model_contract import (fit_context, fit_inputs, key_hash, prediction_context, restrict_inputs,
                              training_partition, transform_inputs)
from ..models.catboost_model import CatBoostAdapter, equivalent_logits
from ..release import file_hash
from ..target_adapters import fit_targets
from .artifacts import atomic_json, atomic_parquet, check_files, exclusive_run, read_json, staging
from .catboost_config import anchor_parameters
from .config import seeds

PRED = dict(classification=['predicted_state_prob_' + str(j) for j in range(3)],
            regression=['predicted_' + field for field in CORE])


def _safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('CatBoost checkpoint path escapes its run')
    return path


def route_a_binding(path, *, config, store):
    from .runtime import versions
    root = Path(path).resolve()
    manifest = read_json(root / 'manifest.json')
    previous = read_json(root / 'config.resolved.yaml')
    lock = read_json(root / 'selection.lock.json')
    lock_hash = file_hash(root / 'selection.lock.json')
    if (manifest['model'] != 'catboost' or manifest['state'] != 'EXPERIMENT_COMPLETE'
            or not manifest['development_complete'] or not manifest['test_complete']
            or manifest['purpose'] != config['purpose'] or previous['catboost_execution']['route'] != 'A'):
        raise ValueError('Route B requires a completed Route A run of the same purpose')
    if (manifest['lock_hash'] != lock_hash or lock['run_id'] != manifest['run_id']
            or lock['purpose'] != manifest['purpose'] or lock['versions'] != manifest['versions']
            or digest({k: v for k, v in lock.items() if k != 'content_hash'}) != lock['content_hash']):
        raise RuntimeError('Route A selection lock is changed or unregistered')
    if (config['catboost_design'] != previous['catboost_design']
            or config['backend'] != previous['backend']
            or config['resources']['threads_per_task'] != previous['resources']['threads_per_task']
            or config['catboost_execution']['architecture'] != previous['catboost_execution']['architecture']
            or config['markets'] != previous['markets'] or config['tasks'] != previous['tasks']):
        raise ValueError('Route A and Route B require the same registered design, scope and compute profile')
    from .config import candidates
    registered = lock['route_b_preregistration']
    if (registered['candidates'] != {task: candidates(config, task) for task in config['tasks']}
            or registered['fixed_anchor'] != {task: anchor_parameters(task) for task in config['tasks']}
            or registered['correction_strengths'] != config['catboost_design']['correction_strengths']):
        raise RuntimeError('Route B parameters differ from the preregistration in the Route A lock')
    expected = versions(previous, store)
    if expected != manifest['versions']:
        raise RuntimeError('Route A software, configuration or release identity differs')
    return dict(run_id=manifest['run_id'], selection_lock_sha256=lock_hash,
                assignments_sha256=file_hash(root / 'test/selection/assignments.json'),
                versions=manifest['versions'])


def _load_reference(reference, *, own_root, source_root=None):
    root = source_root if reference['origin'] == 'route_A' else own_root
    package = _safe_path(root, reference['artifact']) / 'model_package'
    if file_hash(package / 'model.zip') != reference['sha256']:
        raise RuntimeError('Frozen financial checkpoint differs from its recorded hash')
    model = CatBoostAdapter.load(package)
    if model.model_version_ != reference['model_version'] or model.anchor_reference is not None:
        raise RuntimeError('Frozen financial checkpoint identity mismatch')
    return model


def _anchor_values(model, matrix, *, saved=None):
    from ..models.catboost_model import combine_forecast
    raw = model.forecast(matrix)
    values = combine_forecast(model.task, raw, model.parameters, model.prior_)
    if saved is not None:
        np.testing.assert_allclose(values, saved, rtol=1e-12, atol=1e-24)
        values = saved
    result = dict(values=values, raw=raw)
    if model.task == 'classification':
        result['logits'] = equivalent_logits(raw, model.prior_, model.parameters.get('probability_rule', 'native'))
    return result


def predict_checkpoint(directory, prediction, *, store, run_root, route_a_root=None):
    """Load Checkpoint 2 and its immutable Checkpoint 1 and predict from X-only reads."""
    model = CatBoostAdapter.load(directory)
    outer_x = transform_inputs(model.preprocessor, prediction)
    xp = outer_x
    context = prediction_context(prediction, model.preprocessor, model.target, model_id='catboost',
                                 model_version=model.model_version_, input_matrix=outer_x)
    if model.anchor_reference is not None:
        xp = transform_inputs(model.estimator_preprocessor, prediction)
        context = replace(context, preprocessing_version=model.estimator_preprocessor.schema_['schema_version'])
    anchor = None
    if model.anchor_reference is not None:
        financial = _load_reference(model.anchor_reference, own_root=run_root, source_root=route_a_root)
        pred_m = information_view(prediction, 'M', store=store)
        x_m = transform_inputs(financial.preprocessor, pred_m)
        anchor = _anchor_values(financial, x_m)
    return model.predict(xp, context, anchor=anchor)


def _inner(parent, keys, role, start, cutoff):
    result = training_partition(parent, keys, role=role, fit_cutoff=cutoff)
    fold = 'oof-' + start.strftime('%Y-%m')
    return replace(result, context=dict(result.context, fold_id=fold),
                   metadata=result.metadata.assign(fold_id=fold))


class CatBoostAnchors:
    def __init__(self, config, store, identity, root):
        self.config, self.store, self.identity, self.root = config, store, identity, Path(root)
        self.source = Path(config['catboost_execution']['anchor_path'])
        self.cache = OrderedDict()
        self.histories = OrderedDict()
        self.source_assignments = None

    def _fit(self, train, pre, target, params, seed):
        model = CatBoostAdapter(task='classification' if 'future_state_id' in train.y else 'regression',
            preprocessor=pre, target_adapter=target, training_keys=train.keys, parameters=params, seed=seed,
            policy=self.config['policy'], threads=self.config['resources']['threads_per_task'], backend=self.config['backend'])
        return model.fit(transform_inputs(pre, train), target.transform(train.y), fit_context(train))

    def _file_checkpoint(self, path, spec, train, pre, target, parameters, seed):
        """One physical fixed-model fit per eligible history/outer-cutoff identity."""
        with exclusive_run(path.with_name(path.name + '.claim'), wait=True):
            manifest = path / 'checkpoint.json'
            if manifest.is_file():
                saved = read_json(manifest)
                if saved['identity'] != spec:
                    raise RuntimeError('Fixed financial checkpoint content changed')
                check_files(path, saved['files'])
                return CatBoostAdapter.load(path / 'model_package'), False
            with staging(path) as temporary:
                model = self._fit(train, pre, target, parameters, seed)
                model.save(temporary / 'model_package')
                atomic_json(temporary / 'checkpoint.json', dict(identity=spec, model_version=model.model_version_,
                    estimator_fit_calls=len(model.diagnostics_), files={'model_package/model.zip':
                        file_hash(temporary / 'model_package/model.zip')}))
            return model, True

    def _history_path(self, stage, market, task, seed):
        return self.root / 'anchors/oof' / stage / f'{market}-{task}-{seed}'

    def build_history(self, stage, parent_fold):
        design = self.config['catboost_design']
        for market in self.config['markets']:
            for task in self.config['tasks']:
                parent = load_dataset(market_id=market, task=task, information_set='M', fold_id=parent_fold,
                    role='train', quality=self.config['quality'], store=self.store)
                for seed in seeds(self.config, task):
                    path = self._history_path(stage, market, task, seed)
                    spec = dict(versions=self.identity, parent=asdict(fit_context(parent)), seed=seed,
                                task=task, fixed_parameters=anchor_parameters(task), stage=stage)
                    if path.exists():
                        saved = read_json(path / 'manifest.json')
                        if saved['identity'] != spec:
                            raise RuntimeError('Fixed OOF history identity mismatch')
                        check_files(path, saved['files'])
                        continue
                    with staging(path) as temporary:
                        frame, checks = self._build_blocks(parent, task, seed, design)
                        atomic_parquet(temporary / 'forecasts.parquet', frame)
                        atomic_json(temporary / 'manifest.json', dict(identity=spec, blocks=checks,
                            records=len(frame), files={'forecasts.parquet': file_hash(temporary / 'forecasts.parquet')}))

    def _build_blocks(self, parent, task, seed, design):
        dates = parent.keys.asof_date
        parameters = anchor_parameters(task)
        frames, checks = [], []
        for start in pd.date_range(design['oof_start'], dates.max(), freq=f'{design["oof_block_months"]}MS'):
            end = start + pd.DateOffset(months=design['oof_block_months'])
            cutoff = start.tz_localize('Asia/Shanghai') - pd.Timedelta(hours=6)
            mature = parent.metadata.label_available_at.le(cutoff) & parent.metadata.asof_time.le(cutoff)
            block = dates.ge(start) & dates.lt(end)
            if not block.any():
                continue
            train = _inner(parent, parent.keys[mature], 'train', start, cutoff)
            valid = _inner(parent, parent.keys[block], 'validation', start, cutoff)
            latest = train.metadata.label_available_at.max()
            first = valid.metadata.asof_time.min()
            if not latest <= cutoff < first:
                raise RuntimeError('Financial OOF model has mature label or chronology leakage')
            spec = dict(versions=self.identity, fit=asdict(fit_context(train)), stage_rule='fixed_oof',
                        task=task, parameters=parameters, seed=seed, backend=self.config['backend'])
            path = self.root / 'anchors/oof_models' / digest(spec)
            if path.exists():
                # Preprocessing and weights stay frozen even if the last holdout block later gains rows.
                model, fitted = self._file_checkpoint(path, spec, train, None, None, parameters, seed)
            else:
                model, fitted = self._file_checkpoint(path, spec, train, fit_inputs(train), fit_targets(train), parameters, seed)
            outcome_columns = [c for c in valid.metadata if (c.startswith(('label_', 'future_'))
                and c != 'label_version') or c in ('eligible', 'continuous_valid', 'class_valid')]
            historical_input = replace(valid, y=None, context=dict(valid.context, role='prediction'),
                metadata=valid.metadata.drop(columns=outcome_columns).assign(role='prediction'))
            prediction = _anchor_values(model, transform_inputs(model.preprocessor, historical_input))
            matrix = prediction['logits'] if task == 'classification' else prediction['values']
            values = pd.DataFrame(matrix, columns=[f'oof_{j}' for j in range(matrix.shape[1])])
            frames.append(pd.concat([valid.keys, values], axis=1).assign(
                anchor_cutoff=cutoff, latest_anchor_label=latest,
                heldout_asof=valid.metadata.asof_time, label_maturity=valid.metadata.label_available_at))
            checks.append(dict(path=path.relative_to(self.root).as_posix(), checkpoint_sha256=file_hash(path / 'model_package/model.zip'),
                fitted_now=fitted, estimator_fit_calls=len(model.diagnostics_) if fitted else 0,
                training_rows=len(train.keys), training_keys=key_hash(train.keys), heldout_rows=len(valid.keys),
                heldout_keys=key_hash(valid.keys), latest_anchor_label=str(latest), anchor_cutoff=str(cutoff),
                first_heldout_asof=str(first), latest_residual_label=str(valid.metadata.label_available_at.max())))
        table = pd.concat(frames, ignore_index=True)
        if table.duplicated(KEY).any() or len(table) < design['min_oof_rows']:
            raise RuntimeError('Invalid or insufficient fixed OOF training history')
        return table, checks

    def history_evidence(self, stage):
        base = self.root / 'anchors/oof' / stage
        evidence = {}
        for market in self.config['markets']:
            for task in self.config['tasks']:
                for seed in seeds(self.config, task):
                    p = self._history_path(stage, market, task, seed)
                    record = read_json(p / 'manifest.json')
                    check_files(p, record['files'])
                    for block in record['blocks']:
                        if file_hash(_safe_path(self.root, block['path']) / 'model_package/model.zip') != block['checkpoint_sha256']:
                            raise RuntimeError('Financial OOF Checkpoint 1 changed')
                    evidence[p.relative_to(base).as_posix()] = file_hash(p / 'manifest.json')
        return evidence

    def _residual_data(self, stage, market, task, seed, train):
        group = (stage, market, task, seed)
        if group not in self.histories:
            path = self._history_path(*group)
            record = read_json(path / 'manifest.json')
            check_files(path, record['files'])
            self.histories[group] = pd.read_parquet(path / 'forecasts.parquet'), file_hash(path / 'manifest.json')
            if len(self.histories) > 6:
                self.histories.popitem(last=False)
        self.histories.move_to_end(group)
        history, history_hash = self.histories[group]
        key_rows = train.keys.assign(position=np.arange(len(train.keys)),
                                     outer_label= train.metadata.label_available_at)
        paired = key_rows.merge(history, on=KEY, how='inner', validate='one_to_one')
        cutoff = train.metadata.fit_cutoff.iloc[0]
        if (len(paired) < self.config['catboost_design']['min_oof_rows']
                or not (paired.latest_anchor_label.le(paired.anchor_cutoff)
                        & paired.anchor_cutoff.lt(paired.heldout_asof)
                        & paired.outer_label.eq(paired.label_maturity)
                        & paired.label_maturity.le(cutoff)).all()):
            raise RuntimeError('Route B correction depends on an immature or non-OOF residual')
        # The forecast was generated before its own outcome matured. Outer membership supplies y.
        columns = [c for c in paired if c.startswith('oof_')]
        forecast = paired[columns].to_numpy(float)
        positions = paired.position.to_numpy()
        evidence = dict(oof_manifest_sha256=history_hash, rows=len(paired),
            oof_keys_hash=key_hash(paired[KEY]), outer_cutoff=str(cutoff),
            latest_residual_label=str(paired.label_maturity.max()))
        if task == 'classification':
            return dict(positions=positions, baseline=forecast, evidence=evidence)
        residual = train.y.iloc[positions].reset_index(drop=True) - pd.DataFrame(forecast, columns=CORE)
        return dict(positions=positions, residual=residual, evidence=evidence)

    def _development_anchor(self, train, pre, target, task, seed):
        params = anchor_parameters(task)
        spec = dict(versions=self.identity, fit=asdict(fit_context(train)), stage_rule='fixed_B_development',
                    seed=seed, task=task, backend=self.config['backend'], parameters=params)
        path = self.root / 'anchors/development_models' / digest(spec)
        model, _ = self._file_checkpoint(path, spec, train, pre, target, params, seed)
        return model, dict(origin='route_B', artifact=path.relative_to(self.root).as_posix(),
                           sha256=file_hash(path / 'model_package/model.zip'), model_version=model.model_version_), None

    def _test_anchor(self, train, pred, task, seed):
        group = (train.context['market_id'], task, train.context['fold_id'], seed)
        if self.source_assignments is None:
            path = self.source / 'test/selection/assignments.json'
            binding = self.config['catboost_execution']['anchor_identity']
            lock_path = self.source / 'selection.lock.json'
            if (file_hash(path) != binding['assignments_sha256']
                    or file_hash(lock_path) != binding['selection_lock_sha256']):
                raise RuntimeError('Route A anchor assignments or lock changed')
            lock = read_json(lock_path)
            index = {}
            for assignment in read_json(path):
                i = assignment['identity']
                if (i['family'], i['mode'], i['information_set']) != ('catboost', 'retuned_core', 'M'):
                    continue
                key = (i['market_id'], i['task'], i['fold_id'], i['seed'])
                selected = lock['parameters']['|'.join([i['market_id'], i['task'], 'M'])]['parameters']
                if key in index or i['parameters'] != dict(selected, selected=True) or i['versions'] != binding['versions']:
                    raise RuntimeError('Financial attachment is inconsistent with the Route A lock')
                index[key] = assignment
            self.source_assignments = index
        assignment = self.source_assignments[group]
        directory = _safe_path(self.source, assignment['artifact'])
        record = read_json(self.source / 'test/tasks' / (assignment['task_id'] + '.json'))
        if (record['status'] != 'SUCCEEDED' or record['artifact'] != assignment['artifact']
                or record['identity'] != assignment['identity'] or record['fit_id'] != assignment['fit_id']):
            raise RuntimeError('Route A selected anchor record is invalid')
        context = read_json(directory / 'context.json')
        check_files(directory, {k: record['files'][k] for k in ('context.json', 'predictions.parquet', 'model_package/model.zip')})
        forecast = pd.read_parquet(directory / 'predictions.parquet')
        if (context['fit'] != asdict(fit_context(train)) or context['prediction_keys'] != key_hash(pred.keys)
                or not forecast[KEY].equals(pred.keys)):
            raise RuntimeError('Route A financial anchor has a different outer maturity cutoff or keys')
        ref = dict(origin='route_A', artifact=assignment['artifact'], sha256=record['files']['model_package/model.zip'],
                   model_version=context['prediction']['model_version'])
        model = _load_reference(ref, own_root=self.root, source_root=self.source)
        if model.context_ != context['fit']:
            raise RuntimeError('Route A model does not match its training context')
        return model, ref, forecast[PRED[task]].to_numpy()

    def prepare(self, train, pre, target, pred, *, task, stage, seed):
        market, fold = train.context['market_id'], train.context['fold_id']
        key = (stage, market, task, fold, seed)
        if key not in self.cache:
            mt = information_view(train, 'M', store=self.store)
            mp = information_view(pred, 'M', store=self.store)
            if stage == 'development':
                model, ref, saved = self._development_anchor(mt, restrict_inputs(pre, mt), target, task, seed)
            else:
                model, ref, saved = self._test_anchor(mt, mp, task, seed)
            xp = transform_inputs(model.preprocessor, mp)
            anchor = _anchor_values(model, xp, saved=saved)
            fit = self._residual_data(stage, market, task, seed, mt)
            self.cache[key] = anchor, ref, fit, {}
            if len(self.cache) > 6:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]
