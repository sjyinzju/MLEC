"""The preregistered CatBoost search, backend, and bounded acceptance scope."""
from pathlib import Path

from ..common import ROOT
from ..models.catboost_model import RULES, STRENGTHS, TECHNICAL_PURPOSE

CONFIG_PATH = ROOT / 'config/experiments/catboost.yaml'
INFORMATION = ('M', 'M+Z', 'M+Z_star')
DEVELOPMENT_PROBE = ('2020-06', '2021-06', '2022-05')
PROBE_MARKETS = ('000300.SH', '000905.SH')
TECHNICAL_FOLDS = (list(DEVELOPMENT_PROBE[:2]), ['2022-10', '2022-11'])
SEEDS = [3060, 3061, 3062]
ARCHITECTURE_RULE = 'lower_equal_group_mean_paired_five_dimension_loss_tie_multi'
A_LAYOUT = (
    (2, 100, .10, 3, 0), (2, 300, .05, 10, 1), (2, 600, .02, 30, 0),
    (2, 1000, .05, 100, 1), (2, 300, .10, 30, 0),
    (3, 100, .05, 30, 0), (3, 300, .02, 100, 1), (3, 600, .10, 10, 0),
    (3, 1000, .10, 3, 1), (3, 300, .05, 3, 1),
    (4, 100, .02, 10, 1), (4, 300, .10, 100, 0), (4, 600, .05, 3, 0),
    (4, 1000, .02, 10, 0), (4, 100, .10, 100, 1),
    (6, 100, .05, 100, 0), (6, 300, .02, 3, 0), (6, 600, .10, 30, 1),
    (6, 1000, .02, 30, 1), (6, 300, .05, 10, 0),
)
B_LAYOUT = ((2, 60, .05, 10, 0), (2, 140, .05, 3, 1), (2, 220, .025, 30, 0),
            (3, 60, .05, 30, 0), (3, 140, .025, 10, 1), (3, 220, .05, 3, 0))
PARAMETER_NAMES = ('depth', 'iterations', 'learning_rate', 'l2_leaf_reg', 'random_strength')


def anchor_parameters(task):
    values = dict(zip(PARAMETER_NAMES, (3, 120, .05, 10, 0)), boosting_type='Plain')
    return dict(values, architecture='multi') if task == 'regression' else dict(values, probability_rule='native')


def probe_parameters(task, architecture='multi', boosting_type='Plain'):
    values = anchor_parameters(task)
    if task == 'regression':
        values['architecture'] = architecture
    return dict(values, boosting_type=boosting_type)


def candidate_parameters(config, task):
    route = config['catboost_execution']['route']
    architecture = config['catboost_execution'].get('architecture', 'multi')
    layout = A_LAYOUT if route == 'A' else B_LAYOUT
    count = config['search']['candidate_count']
    if config['purpose'] == TECHNICAL_PURPOSE:
        layout = [layout[0], layout[5] if route == 'A' else layout[3]]
    for j, row in enumerate(layout[:count]):
        params = dict(zip(PARAMETER_NAMES, row))
        ordered = config['backend'] == 'cpu' and route == 'A' and j in {1, 5, 8, 13, 16, 19}
        if task == 'regression':
            params['architecture'] = architecture if route == 'A' else 'multi'
            ordered = ordered and params['architecture'] == 'independent'
        elif route == 'A' and (j in {3, 8, 11, 16, 19} or
                               config['purpose'] == TECHNICAL_PURPOSE and j == 1):
            params['auto_class_weights'] = 'SqrtBalanced'
        params['boosting_type'] = 'Ordered' if ordered else 'Plain'
        yield params


def configure(base, *, route, architecture, technical=False, anchor_path=None, anchor_identity=None):
    from copy import deepcopy
    config = deepcopy(base)
    config['catboost_execution'] = dict(route=route, architecture=architecture)
    if route == 'B':
        config['catboost_execution'].update(anchor_path=str(Path(anchor_path).resolve()), anchor_identity=anchor_identity)
    if technical:
        config.update(purpose=TECHNICAL_PURPOSE, markets=[PROBE_MARKETS[0]])
        config['search'].update(candidate_count=2, finalists=1, stability_seeds=SEEDS[:2])
    elif route == 'B':
        config['search']['candidate_count'] = len(B_LAYOUT)
    return config


def validate_design(config):
    search = config['search']
    design = config['catboost_design']
    technical = config['purpose'] == TECHNICAL_PURPOSE
    route = config['catboost_execution']['route']
    if route not in ('A', 'B') or config['catboost_execution']['architecture'] not in ('multi', 'independent'):
        raise ValueError('Invalid CatBoost route or regression architecture')
    expected = (2, 1, SEEDS[:2]) if technical else (len(A_LAYOUT if route == 'A' else B_LAYOUT), 3, SEEDS)
    if (search['candidate_count'], search['finalists'], search['stability_seeds']) != expected:
        raise ValueError('CatBoost candidate and seed budgets must match the preregistered route')
    if search['coarse_months'] != list(range(1, 13)) or search['screening_seed'] != SEEDS[0]:
        raise ValueError('CatBoost screens and reviews all registered development months')
    if design != dict(version='catboost-dual-route-v1', architecture_rule=ARCHITECTURE_RULE,
                      probability_rules=list(RULES), correction_strengths=list(STRENGTHS),
                      oof_start='2017-01-01', oof_block_months=6, min_oof_rows=52,
                      feature_projection='shared_affine_unweighted_catboost_quantization_32',
                      anchor_rule='fixed_plain_multi_or_native_before_B_frozen_route_A_for_C',
                      interpretation='historical_test_followup'):
        raise ValueError('CatBoost design contract differs from the registered rules')
    if config.get('feature_extension') != 'z_star' or config['backend'] not in ('cpu', 'gpu'):
        raise ValueError('CatBoost uses the sealed extended study and one explicit backend')
    if config['policy']['convergence_retries'] or config['policy']['class_weight'] is not None:
        raise ValueError('CatBoost uses fixed iterations and candidate-specific class weighting')
    if route == 'B' and not config['catboost_execution'].get('anchor_identity'):
        raise ValueError('CatBoost B must bind a completed Route A lock')
    if config['backend'] == 'gpu' and config['resources']['cpu_workers'] != 1:
        raise ValueError('The CatBoost GPU profile uses one process on device 0')


def validate_parameters(task, params):
    for key in PARAMETER_NAMES:
        if key not in params:
            raise ValueError('CatBoost missing parameter: ' + key)
    if (params['depth'] not in (2, 3, 4, 6) or not 1 <= params['iterations'] <= 1000
            or not 0 < params['learning_rate'] <= .1 or params['l2_leaf_reg'] <= 0
            or params['random_strength'] not in (0, 1) or params['boosting_type'] not in ('Plain', 'Ordered')):
        raise ValueError('Invalid CatBoost complexity or boosting parameters')
    if task == 'regression' and params.get('architecture') not in ('multi', 'independent'):
        raise ValueError('Invalid CatBoost regression architecture')
    if params.get('auto_class_weights') not in (None, 'SqrtBalanced'):
        raise ValueError('Invalid CatBoost class weighting')
    if params.get('probability_rule', 'native') not in RULES:
        raise ValueError('Invalid CatBoost probability processing rule')
    if params.get('strength', 1.) not in STRENGTHS or params.get('positive_strength', .25) not in STRENGTHS[1:]:
        raise ValueError('Invalid CatBoost incremental strength')
