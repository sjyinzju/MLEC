"""Run and verify isolated development, serialization and two-route acceptance."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import hashlib
import json
import re

import numpy as np
import pandas as pd

from ..common import ROOT
from ..framework import load_dataset
from ..interface_acceptance import assert_interface_accepted
from ..models.catboost_model import TECHNICAL_PURPOSE
from ..release import file_hash
from .artifacts import atomic_json, check_files, read_json
from .catboost_anchors import PRED, predict_checkpoint, route_a_binding
from .catboost_config import CONFIG_PATH, configure
from .catboost_export import export_catboost_run
from .catboost_pipeline import CatBoostPipeline, RECEIPT
from .catboost_probes import development_probe, numeric_probe, synthetic_controls, throughput
from .config import validate_config
from .runtime import environment, versions

EVIDENCE = RECEIPT.parent
PORTABLE_EVIDENCE = ('architecture_comparison.csv', 'real_regression.csv', 'real_classifier.csv',
                     'numeric.json', 'known_signal.json', 'throughput.json', 'bounded_runs.json')


def base_config():
    return read_json(CONFIG_PATH)


def acceptance_versions(config, store):
    v = versions(config, store)
    return {key: value for key, value in v.items() if key not in ('config_hash', 'catboost_route')}


def verify_acceptance(config, store):
    record = read_json(RECEIPT)
    if (record.get('status') != 'ACCEPTED' or record.get('purpose') != TECHNICAL_PURPOSE
            or record.get('base_config_sha256') != file_hash(CONFIG_PATH)
            or record.get('versions') != acceptance_versions(config, store)
            or record.get('formal_backend') != config['backend']
            or record.get('architecture') != config['catboost_execution']['architecture']):
        raise RuntimeError('CatBoost needs a current code, dependency, configuration and data bound acceptance receipt')
    if set(record['evidence_files']) != set(PORTABLE_EVIDENCE):
        raise RuntimeError('CatBoost acceptance evidence is incomplete')
    check_files(EVIDENCE, record['evidence_files'])
    return record


def _archive_proof(path):
    with ZipFile(path) as z:
        root = next(name for name in z.namelist() if name.endswith('/EXPORT_MANIFEST.json'))
        manifest = json.loads(z.read(root))
        for name, expected in manifest['files'].items():
            with z.open(name) as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                    raise RuntimeError('Export SHA-256 discrepancy: ' + name)
        if not any(name.endswith('/catboost_probability_by_class.csv') for name in manifest['files']):
            raise RuntimeError('Missing classified report table from result export')
    return dict(bytes=path.stat().st_size, sha256=file_hash(path), checked_members=len(manifest['files']),
                purpose=manifest['identity']['purpose'], route=manifest['route'])


def _verify_checkpoints(run, store, config, source=None):
    root = Path(run)
    checked = []
    for stage in ('development', 'test'):
        assignments = read_json(root / stage / 'selection/assignments.json')
        seen = set()
        for part in assignments:
            ident = part['identity']
            if ident['family'] != 'catboost' or ident['mode'] != 'retuned_core':
                continue
            group = (ident['task'], ident['information_set'])
            folder = root / part['artifact']
            if group in seen or not (folder / 'model_package/model.zip').is_file():
                continue
            pred = load_dataset(market_id=ident['market_id'], task=ident['task'],
                fold_id=ident['fold_id'], information_set=ident['information_set'],
                role='prediction', quality=config['quality'], store=store)
            actual = predict_checkpoint(folder / 'model_package', pred, store=store, run_root=root,
                                        route_a_root=source)
            expected = pd.read_parquet(folder / 'predictions.parquet')
            pd.testing.assert_frame_equal(actual, expected, check_exact=config['backend'] == 'cpu',
                                          rtol=1e-12, atol=1e-24)
            seen.add(group)
            checked.append(dict(stage=stage, task=ident['task'], information_set=ident['information_set'],
                model_version=actual.model_version.iloc[0], prediction_rows=len(actual),
                max_prediction_error=float(np.max(np.abs((actual[PRED[ident['task']]] -
                    expected[PRED[ident['task']]]).to_numpy())))))
        if len(seen) != 6:
            raise RuntimeError('Acceptance did not reload both tasks and all three information sets')
    return checked


def _run_evidence(run, store, config, source=None):
    a = export_catboost_run(run)
    root = Path(run)
    manifest = read_json(root / 'manifest.json')
    tables = {stage: read_json(root / stage / 'report_manifest.json')['tables'] for stage in ('development', 'test')}
    links = {}
    for stage, path in [('development', root / 'development/report.md'), ('test', root / 'report.md')]:
        cited = re.findall(r'\]\((tables/[^)]+)\)', path.read_text(encoding='utf8'))
        if not cited or any(not (path.parent / ref).is_file() for ref in cited):
            raise RuntimeError('Missing report link target in ' + str(path))
        links[stage] = len(cited)
    required = {'catboost_probability_quality', 'catboost_probability_by_class',
                'core_classification', 'core_regression', 'macro_increment', 'warning_value',
                'catboost_selection_stability', 'catboost_baseline_pairs'}
    if source:
        required.update({'catboost_mechanism_comparisons', 'catboost_zero_strength_rate'})
    if any(not required.issubset(stage_tables) for stage_tables in tables.values()):
        raise RuntimeError('Complete bounded report table set is missing')
    tasks = pd.read_parquet(root / 'tasks.parquet').drop_duplicates('fit_id')
    checkpoints = _verify_checkpoints(root, store, config, source=source)
    fits = sum(int(v) for v in tasks.estimator_fit_calls.dropna())
    extra = {}
    if source:
        oof = [read_json(p) for p in root.glob('anchors/oof/*/*/manifest.json')]
        fixed = [read_json(p) for p in root.glob('anchors/development_models/*/checkpoint.json')]
        blocks = [b for r in oof for b in r['blocks']]
        source_hash_before_after = file_hash(Path(source) / 'selection.lock.json')
        base = pd.read_csv(root / 'tables/catboost_correction_strengths.csv')
        extra.update(half_year_blocks_audited=len(blocks), fitted_oof_estimators=sum(b['estimator_fit_calls'] for b in blocks),
            reused_oof_blocks=sum(not b['fitted_now'] for b in blocks), fixed_development_anchors=len(fixed),
            earliest_residual_rows=int(base.residual_rows.min()), zero_strength_groups=int(
                base.loc[base.strength.eq(0.), ['market_id', 'task', 'information_set']].drop_duplicates().shape[0]),
            unchanged_route_A_lock=source_hash_before_after == config['catboost_execution']['anchor_identity']['selection_lock_sha256'])
    return dict(run_id=manifest['run_id'], purpose=manifest['purpose'], lock_sha256=manifest['lock_hash'],
        schedule=dict(development=manifest['development_folds'], shadow_test=manifest['test_folds']),
        route=config['catboost_execution']['route'], scored_report_tables=tables, report_links_checked=links,
        logical_tasks=int(len(pd.read_parquet(root / 'tasks.parquet'))),
        physical_tasks=int(len(tasks)), estimator_fit_calls=fits, reload_checks=checkpoints,
        files_in_fit_stages=sum(1 for p in root.glob('*/fits/**/*') if p.is_file()),
        recorded_fit_artifact_bytes=int(tasks.artifact_bytes.fillna(0).sum()),
        export=_archive_proof(a), **extra)


def bounded(base, store, root, architecture):
    base = deepcopy(base)
    base['output_root'] = str(Path(root).resolve())
    if Path(base['output_root']).is_relative_to(store.root.resolve()):
        raise ValueError('Technical evidence must be isolated from the sealed data directory')
    base['resources']['cpu_workers'] = min(2, base['resources']['cpu_workers'])
    a = configure(base, route='A', architecture=architecture, technical=True)
    started = perf_counter()
    ap = CatBoostPipeline(a, store, suite='technical', resume=True)
    arun = ap.run(execute=True)
    a_result = _run_evidence(arun, store, a)
    b = configure(base, route='B', architecture=architecture, technical=True, anchor_path=arun,
                  anchor_identity={'pending': True})
    b['catboost_execution']['anchor_identity'] = route_a_binding(arun, config=b, store=store)
    bp = CatBoostPipeline(b, store, suite='technical', resume=True)
    brun = bp.run(execute=True)
    return dict(A=a_result, B=_run_evidence(brun, store, b, source=arun), seconds=perf_counter() - started)


def run_acceptance(base, store, *, root, portable_smoke=False, execute=False):
    if not execute:
        raise ValueError('CatBoost technical fitting requires explicit --execute')
    assert_interface_accepted(data_root=store.root, feature_extension='z_star')
    env = environment('catboost', base['backend'])
    if portable_smoke:
        accepted = read_json(RECEIPT)
        architecture = accepted['architecture']
        verify_acceptance(configure(base, route='A', architecture=architecture), store)
        return bounded(base, store, root, architecture)
    if (ROOT / 'package.manifest.json').exists():
        raise RuntimeError('Extracted packages run --portable-smoke and preserve source evidence')
    from .portable import validate_source_receipt
    validate_source_receipt(read_json(ROOT / 'reports/market_state/model_io/test_results.json'))
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    print('catboost bounded numeric and signal checks', flush=True)
    number = numeric_probe()
    known = synthetic_controls()
    atomic_json(EVIDENCE / 'numeric.json', number)
    atomic_json(EVIDENCE / 'known_signal.json', known)
    if not all(row['passed'] for row in known):
        raise RuntimeError('A preregistered CatBoost known-signal comparator failed')
    print('catboost real architecture and probability comparisons', flush=True)
    data = development_probe(base, store)
    for key, filename in [('paired_architecture', 'architecture_comparison.csv'),
                          ('classification', 'real_classifier.csv'), ('regression', 'real_regression.csv')]:
        data[key].to_csv(EVIDENCE / filename, index=False)
    print('catboost bounded throughput', flush=True)
    speeds = throughput(base, store)
    atomic_json(EVIDENCE / 'throughput.json', speeds)
    print('catboost bounded route A then route B', flush=True)
    result = bounded(base, store, root, data['architecture'])
    atomic_json(EVIDENCE / 'bounded_runs.json', result)
    a = validate_config(configure(base, route='A', architecture=data['architecture']))
    receipt = dict(status='ACCEPTED', purpose=TECHNICAL_PURPOSE, formal_backend=base['backend'],
        environment=env, versions=acceptance_versions(a, store), architecture=data['architecture'],
        architecture_five_dimension_means=data['loss_means'], base_config_sha256=file_hash(CONFIG_PATH),
        formal_c_fits=0, evidence_files={name: file_hash(EVIDENCE / name) for name in PORTABLE_EVIDENCE},
        bounded_routes={route: dict(run_id=result[route]['run_id'], export=result[route]['export'])
                        for route in ('A', 'B')})
    atomic_json(RECEIPT, receipt)
    return verify_acceptance(a, store)
