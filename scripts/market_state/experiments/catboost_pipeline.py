"""CatBoost selection and checkpoints on top of the shared experiment pipeline."""
from functools import cached_property

import numpy as np
import pandas as pd

from ..common import CORE, KEY, ROOT, digest
from ..model_contract import key_hash, truth_hash
from ..models.catboost_model import RULES, STRENGTHS
from ..release import file_hash
from .artifacts import read_json
from .catboost_anchors import CatBoostAnchors, route_a_binding
from .catboost_config import B_LAYOUT, anchor_parameters
from .catboost_runtime import variant_scores
from .config import candidates
from .pipeline import Pipeline

RECEIPT = ROOT / 'reports/model_build/catboost/acceptance.json'


class CatBoostPipeline(Pipeline):
    @property
    def route(self):
        return self.config['catboost_execution']['route']

    @cached_property
    def anchors(self):
        return CatBoostAnchors(self.config, self.store, self.identity, self.root)

    def initialize(self):
        if not self.catboost_technical:
            from .catboost_acceptance import verify_acceptance
            verify_acceptance(self.config, self.store)
        if self.route == 'B':
            execution = self.config['catboost_execution']
            binding = route_a_binding(execution['anchor_path'], config=self.config, store=self.store)
            if binding != execution['anchor_identity']:
                raise RuntimeError('Route A identity changed before Route B launch')
        return super().initialize()

    def candidate_score(self, records, task, candidate, expected_months):
        score = super().candidate_score(records, task, candidate, expected_months)
        if not score['valid']:
            return score
        # Bind every candidate and seed to the same dated labels, including the regression vector.
        parts = [self.root / record['artifact'] for record in records]
        frame = pd.concat([pd.read_parquet(p / 'losses.parquet') for p in parts], ignore_index=True)
        score['cohort_hash'] = digest([key_hash(frame[KEY]),
            truth_hash(frame[['future_state_id'] if task == 'classification' else CORE])])
        variants = STRENGTHS if self.route == 'B' else RULES if task == 'classification' else ()
        if variants:
            raw = pd.concat([pd.read_parquet(p / 'catboost_forecasts.parquet') for p in parts], ignore_index=True)
            context = read_json(parts[0] / 'context.json')
            for_scores = [variant_scores(raw, frame, task, context['schema'], context['fixed_scale'],
                                         candidate['parameters'], variant) for variant in variants]
            score['variant_losses'] = [dict(variant=v, loss=float(f.loss.mean()),
                **({'brier': float(f.brier.mean())} if task == 'classification' else {}))
                for v, f in zip(variants, for_scores)]
        return score

    def combine_seeds(self, candidate, per_seed, task, seed_ids):
        first = per_seed[0]
        result = dict(candidate, expected_months=first['expected_months'],
                      per_seed=dict(zip(map(str, seed_ids), per_seed)))
        if not all(row['valid'] for row in per_seed):
            return dict(result, valid=False, score=None, reason='REQUIRED_MONTH_OR_SEED_FAILED')
        if len({row['cohort_hash'] for row in per_seed}) != 1:
            raise RuntimeError('CatBoost seeds have different dated scoring labels')
        result.update(cohort_hash=first['cohort_hash'], n=first['n'], valid=True)
        variants = first.get('variant_losses')
        if variants:
            losses = np.array([[v['loss'] for v in row['variant_losses']] for row in per_seed])
            means = losses.mean(axis=0)
            best = int(means.argmin())
            result['variant_mean_losses'] = [
                dict(v, loss=float(mean)) for v, mean in zip(variants, means)]
            params = dict(candidate['parameters'])
            if self.route == 'B':
                pos = int(means[1:].argmin()) + 1
                params.update(strength=STRENGTHS[best], positive_strength=STRENGTHS[pos])
            else:
                params['probability_rule'] = RULES[best]
            result['parameters'] = params
            values = losses[:, best]
        else:
            values = np.array([row['score'] for row in per_seed])
        return dict(result, score=float(values.mean()), seed_loss_std=float(values.std()),
                    selected_scores_by_seed=dict(zip(map(str, seed_ids), map(float, values))))

    def run_development(self, *, execute=False):
        if execute and self.route == 'B':
            self.anchors.build_history('development', self.development[-1])
        return super().run_development(execute=execute)

    def prepare_test(self):
        if self.route == 'B':
            self.anchors.build_history('test', self.test[-1])
            self.anchors.history_evidence('test')

    def lock_payload(self):
        payload = super().lock_payload()
        payload['model_rules']['catboost'] = self.config['catboost_design']
        execution = self.config['catboost_execution']
        payload['catboost_execution'] = {k: v for k, v in execution.items() if k != 'anchor_path'}
        if self.route == 'A':
            # The Route B catalog is part of A's lock, before A opens any C outcomes.
            from copy import deepcopy
            design = deepcopy(self.config)
            design['catboost_execution']['route'] = 'B'
            if not self.catboost_technical:
                design['search']['candidate_count'] = len(B_LAYOUT)
            payload['route_b_preregistration'] = dict(
                candidates={task: candidates(design, task) for task in self.config['tasks']},
                fixed_anchor={task: anchor_parameters(task) for task in self.config['tasks']},
                correction_strengths=list(STRENGTHS), holdouts='six-month forward folds from 2017',
                primary_rule='paired same-weeks mean loss across seeds; best positive at selected structure')
        else:
            payload['catboost_oof_development'] = self.anchors.history_evidence('development')
        if not self.catboost_technical:
            payload['technical_acceptance_sha256'] = file_hash(RECEIPT)
        return payload
