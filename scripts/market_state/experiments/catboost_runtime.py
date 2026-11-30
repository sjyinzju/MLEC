"""Monthly CatBoost fitting, replay, and loss evaluation for forecast variants."""
from dataclasses import asdict, replace
from functools import partial

import numpy as np
import pandas as pd

from ..common import KEY, digest
from ..model_contract import fit_context, fit_inputs, key_hash, prediction_context, training_partition, transform_inputs
from ..models.catboost_model import CatBoostAdapter, combine_forecast, make_probabilities, output_frame
from .artifacts import check_files, read_json
from .catboost_anchors import CatBoostAnchors, PRED
from .scoring import add_losses


def forecast_frame(keys, raw, prior, anchor):
    frame = keys.copy()
    for prefix, values in [('raw', raw), ('prior', prior),
                           *((f'anchor_{k}', v) for k, v in (anchor or {}).items())]:
        if values is None:
            continue
        a = np.asarray(values, dtype=float)
        if a.ndim == 1:
            a = np.tile(a, (len(keys), 1))
        frame[[f'{prefix}_{j}' for j in range(a.shape[1])]] = a
    return frame


def read_forecast(frame, task):
    width = len(PRED[task])

    def values(prefix):
        names = [f'{prefix}_{j}' for j in range(width)]
        return frame[names].to_numpy() if names[0] in frame else None

    anchor = values('anchor_values')
    if anchor is not None:
        anchor = dict(values=anchor, logits=values('anchor_logits'), raw=values('anchor_raw'))
    return values('raw'), values('prior'), anchor


def variant_scores(frame, scores, task, schema, fixed_scale, parameters, variant):
    paired = scores[KEY].merge(frame, on=KEY, how='left', validate='one_to_one')
    raw, prior, anchor = read_forecast(paired, task)
    values = combine_forecast(task, raw, parameters, prior, anchor, variant=variant)
    if not np.isfinite(values).all():
        raise RuntimeError('Stored CatBoost forecast does not cover the scoring cohort')
    updated = scores.copy()
    updated[PRED[task]] = values
    if task == 'classification':
        updated['predicted_state_id'] = np.asarray(schema['class_ids'])[values.argmax(axis=1)]
    return add_losses(updated, task, schema, fixed_scale)


def probability_evidence(frame, task, parameters, final):
    raw, prior, anchor = read_forecast(frame, task)
    base_raw = raw if anchor is None else anchor['logits'] + raw
    native = make_probabilities(base_raw, prior, 'native')
    result = frame[KEY].copy()
    fields = [('native_logit', base_raw), ('native_state_prob', native),
              ('train_history_prob', prior), ('predicted_state_prob', final)]
    if anchor is not None:
        fields.extend([('increment_logit', raw), ('anchor_effective_logit', anchor['logits']),
                       ('anchor_native_logit', anchor['raw']), ('anchor_state_prob', anchor['values'])])
    for prefix, matrix in fields:
        result[[f'{prefix}_{j}' for j in range(matrix.shape[1])]] = matrix
    result['probability_rule'] = parameters.get('probability_rule', 'native') if anchor is None else 'logit_correction'
    if anchor is not None:
        result['correction_strength'] = parameters.get('strength', 1.)
        result['positive_strength'] = parameters.get('positive_strength', 1.)
    return result


class CatBoostRuntime:
    def __init__(self, owner, root):
        self.owner, self.config, self.store = owner, owner.config, owner.store
        route = self.config['catboost_execution']['route']
        self.anchors = CatBoostAnchors(self.config, self.store, owner.identity, root) if route == 'B' else None
        self.lineage = dict(owner.macro_lineage)
        for group, columns in self.store.spec['z_star_groups'].items():
            self.lineage.update({column: group for column in columns})
        for interaction in self.store.spec['z_star_interactions']:
            self.lineage[interaction['feature']] = self.lineage[interaction['macro_feature']]

    def _replay(self, ident, destination, train, pred):
        if not ident['parameters'].get('selected') or ident['stage'] != 'development':
            return None
        physical = {k: v for k, v in ident.items() if k != 'mode'}
        physical['parameters'] = {k: v for k, v in physical['parameters'].items()
                                  if k not in ('selected', 'probability_rule', 'strength', 'positive_strength')}
        path = destination.parent / digest(physical)
        if not path.exists():
            return None
        record = read_json(path / 'artifact.json')
        if record['identity'] != physical:
            raise RuntimeError('CatBoost forecast cache has a different task identity')
        check_files(path, record['files'])
        evidence = read_json(path / 'context.json')
        if evidence['fit'] != asdict(fit_context(train)) or evidence['prediction_keys'] != key_hash(pred.keys):
            raise RuntimeError('CatBoost replay cache has different fit or prediction keys')
        frame = pd.read_parquet(path / 'catboost_forecasts.parquet')
        if not frame[KEY].equals(pred.keys):
            raise RuntimeError('CatBoost replay rows are misaligned')
        return (frame, evidence['catboost_weights_version'], evidence['catboost_correction'], path.name,
                evidence['prediction']['preprocessing_version'])

    def forecast(self, identity, destination, save_package, train, pre, target, pred, X, Xp):
        params = identity['parameters']
        key = identity['information_set']
        frozen, reference, fit = None, None, None
        seed, task = identity['seed'], identity['task']
        record = self._replay(identity, destination, train, pred) if not save_package else None
        if record is not None:
            frame, weights, correction_evidence, replay, preprocessing_version = record
            raw, prior, frozen = read_forecast(frame, task)
            return self._result(params, task, pred, pre, target, Xp, frame, raw, prior, frozen,
                                weights, correction_evidence, preprocessing_version, model=None, replay=replay)
        entry = next(reversed(self.owner.cache.values()))
        pool_caches = entry.setdefault('catboost_pools', {})
        estimator_xp = Xp
        if self.anchors is not None:
            frozen, reference, fit, pool_caches = self.anchors.prepare(
                train, pre, target, pred, task=task, stage=identity['stage'], seed=seed)
            cache = entry.setdefault('catboost_residual_inputs', {})
            cohort_key = (key, fit['evidence']['oof_keys_hash'])
            if cohort_key not in cache:
                residual = training_partition(train, train.keys.iloc[fit['positions']], role='train',
                                              fit_cutoff=train.metadata.fit_cutoff.iloc[0])
                residual_pre = fit_inputs(residual)
                cache[cohort_key] = (residual_pre, transform_inputs(residual_pre, residual),
                                     transform_inputs(residual_pre, pred))
            residual_pre, residual_x, estimator_xp = cache[cohort_key]
            fit = dict(fit, preprocessor=residual_pre, matrix=residual_x)
        model = CatBoostAdapter(task=task, preprocessor=pre, target_adapter=target, training_keys=train.keys,
                                parameters=params, seed=seed, policy=self.config['policy'], backend=identity['backend'],
                                threads=self.config['resources']['threads_per_task'], macro_lineage=self.lineage,
                                anchor_reference=reference)
        model.fit(X, target.transform(train.y), fit_context(train), correction=fit,
                  pool_cache=pool_caches.setdefault(key, {}))
        raw = model.forecast(estimator_xp)
        frame = forecast_frame(pred.keys, raw, model.prior_, frozen)
        correction_evidence = None if fit is None else dict(fit['evidence'], checkpoint_1=reference)
        return self._result(params, task, pred, pre, target, Xp, frame, raw, model.prior_, frozen,
                            model.weights_version_, correction_evidence,
                            model.estimator_preprocessor.schema_['schema_version'], model=model, replay=None)

    @staticmethod
    def _result(params, task, pred, pre, target, Xp, frame, raw, prior, anchor, weights,
                correction_evidence, preprocessing_version, *, model, replay):
        version = CatBoostAdapter.version_for(weights, params)
        context = prediction_context(pred, pre, target, model_id='catboost', model_version=version, input_matrix=Xp)
        context = replace(context, preprocessing_version=preprocessing_version)
        output = output_frame(task, raw, context, target.schema_, params, prior, anchor)
        evidence = (probability_evidence(frame, task, params, output[PRED[task]].to_numpy())
                    if task == 'classification' else None)
        return dict(model=model, context=context, output=output, probability=evidence, frame=frame,
                    details=dict(catboost_weights_version=weights, catboost_correction=correction_evidence,
                                 replayed_catboost_fit_id=replay),
                    predict=partial(model.predict, anchor=anchor) if model is not None else None)
