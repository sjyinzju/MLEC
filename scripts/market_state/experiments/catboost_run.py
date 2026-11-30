"""Separate operator entry points for formal CatBoost A and B."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import json
import os

from .artifacts import atomic_json, read_json
from .catboost_acceptance import RECEIPT, base_config, run_acceptance, verify_acceptance
from .catboost_anchors import route_a_binding
from .catboost_config import B_LAYOUT, CONFIG_PATH, configure
from .catboost_export import export_catboost_run
from .catboost_pipeline import CatBoostPipeline
from .config import candidates, data_store, validate_config
from .reports import summarize
from .runtime import fold_lists, preflight as preflight_config


def _profiles(base, store):
    if RECEIPT.is_file():
        architecture = read_json(RECEIPT)['architecture']
        verify_acceptance(configure(base, route='A', architecture=architecture), store)
        return architecture, read_json(RECEIPT.parent / 'throughput.json')
    return None, []


def formal_plan(base, store, *, architecture, speed):
    dev, test = map(len, fold_lists(store))
    markets = len(base['markets'])
    result = dict(purpose='READ_ONLY_PLAN', actual_estimator_fits=0,
                  backend=base['backend'], cpu_detected=os.cpu_count(),
                  regression_architecture=architecture, development_months=dev, test_months=test,
                  cohorts='same dated training, prediction and eligible scoring keys across the three information sets',
                  worker_throughput=speed, routes={})
    n = len(base['search']['stability_seeds'])
    review = base['search']['finalists']
    architecture = architecture or 'independent'
    for route in ('A', 'B'):
        cfg = configure(base, route=route, architecture=architecture, anchor_path='.', anchor_identity={'plan': True})
        c = cfg['search']['candidate_count']
        base_models = 7 if architecture == 'independent' and route == 'A' else 1
        est_market_month = c + review * (n - 1)
        searched = markets * 3 * 2 * dev * est_market_month
        variants = 6 if route == 'A' else 3
        distinct = 5 if route == 'A' else 3  # Retuned M and fixed-M M share a physical fit.
        logical = dict(development_search=searched, development_selected=markets * 2 * (variants * n + 2) * dev,
                       test_selected=markets * 2 * (variants * n + 2) * test)
        search_fits = markets * 3 * (1 + base_models) * dev * est_market_month
        # Replay of complete search forecasts covers all own winners except the last development month.
        # Refits can still occur for the fixed M parameter transfer and retained last-month assets.
        dev_fit_upper = markets * (1 + base_models) * n * (distinct + (dev - 1) * (2 if route == 'A' else 0))
        test_fit_upper = markets * (1 + base_models) * n * distinct * test
        half_year = (2026 - 2017) * 2 + 2
        fixed_history = markets * 2 * n * half_year if route == 'B' else 0
        fixed_dev_anchors = markets * 2 * n * dev if route == 'B' else 0
        fit_upper = search_fits + dev_fit_upper + test_fit_upper + fixed_history + fixed_dev_anchors
        measurement = next((v for v in speed if v['workers'] == base['resources']['cpu_workers']), None)
        eta = None if measurement is None else fit_upper / measurement['warm_estimators_per_second'] / 3600
        evidence = read_json(RECEIPT.parent / 'bounded_runs.json')[route] if speed else None
        result['routes'][route] = dict(development_candidates=c, full_review_finalists=review,
            seeds=base['search']['stability_seeds'], planned_logical_monthly_tasks=logical,
            estimator_fit_upper_before_retries=fit_upper, per_stage_estimators=dict(search=search_fits,
                selected_development_at_most=dev_fit_upper, selected_test_at_most=test_fit_upper,
                unique_fixed_half_year_history=fixed_history, fixed_B_development_anchors=fixed_dev_anchors,
                new_Route_A_C_anchors=0), configured_workers=base['resources']['cpu_workers'],
            threads_per_model=base['resources']['threads_per_task'],
            benchmark_equivalent_hours=eta,
            note='benchmark equivalent is not a wall-clock bound; it uses twelve real 100/300-tree fits, excludes long candidates, retries, reporting and I/O',
            artifact_budget_gib=cfg['resources']['max_run_gb'], free_space_floor_gib=cfg['resources']['minimum_free_gb'],
            bounded_recorded_fit_bytes=None if evidence is None else evidence['recorded_fit_artifact_bytes'],
            catalogs={t: candidates(cfg, t) for t in base['tasks']})
    return result


def _resolve_a(output_root, explicit):
    if explicit:
        return Path(explicit).resolve()
    roots = []
    for manifest in sorted((Path(output_root) / 'catboost').glob('*/manifest.json')):
        rec = read_json(manifest)
        if rec.get('purpose') == 'RESEARCH' and rec.get('state') == 'EXPERIMENT_COMPLETE' and (
                rec['versions'].get('catboost_route') == 'A'):
            roots.append(manifest.parent.resolve())
    if len(roots) != 1:
        raise ValueError('Route B needs --route-a <completed A run> when the result directory has zero or multiple completed A runs')
    return roots[0]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'preflight', 'technical', 'pipeline', 'summarize', 'export', 'package'])
    parser.add_argument('--route', choices=['A', 'B'], default='A')
    parser.add_argument('--data-root')
    parser.add_argument('--output-root')
    parser.add_argument('--run-id')
    parser.add_argument('--run', help='Completed result directory for summarize or export')
    parser.add_argument('--route-a', help='Explicit completed Route A run directory for Route B')
    parser.add_argument('--cpu-workers', type=int)
    parser.add_argument('--destination')
    parser.add_argument('--wheelhouse')
    parser.add_argument('--stage', choices=['development', 'test'], default='test')
    parser.add_argument('--portable-smoke', action='store_true', help='Repeat both bounded pipelines in an extracted package')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.action in ('summarize', 'export'):
        if not args.run:
            parser.error('Provide --run with an explicit result directory')
        run = Path(args.run).resolve()
        if read_json(run / 'manifest.json')['model'] != 'catboost':
            parser.error('Select a CatBoost result directory')
        if args.action == 'summarize':
            print(json.dumps({k: len(v) for k, v in summarize(run, stage=args.stage).items()}, indent=2))
        else:
            print(export_catboost_run(run, args.destination))
        return
    if args.action in ('pipeline', 'technical') and not args.execute:
        parser.error('Use --execute to authorize explicitly named training')
    base = base_config()
    if args.data_root is not None:
        base['data_root'] = str(Path(args.data_root).resolve())
    if args.output_root is not None:
        base['output_root'] = str(Path(args.output_root).resolve())
    if args.cpu_workers is not None:
        if args.cpu_workers < 0:
            parser.error('--cpu-workers must be nonnegative (0 = auto)')
        base['resources']['cpu_workers'] = args.cpu_workers
    store = data_store(base)
    if args.action == 'technical':
        root = args.output_root or 'results/catboost_technical'
        proof = run_acceptance(base, store, root=root, portable_smoke=args.portable_smoke, execute=True)
        if args.portable_smoke:
            atomic_json(Path(root) / 'portable_smoke.json', proof)
        print(json.dumps(proof, indent=2))
        return
    if args.action == 'package':
        if not args.destination:
            parser.error('Provide --destination for the new portable directory')
        from .portable import package
        print(package(args.destination, store, model='catboost', wheelhouse=args.wheelhouse))
        return
    architecture, speed = _profiles(base, store)
    if args.action == 'plan':
        plan = formal_plan(base, store, architecture=architecture, speed=speed)
        if args.destination:
            atomic_json(args.destination, plan)
        print(json.dumps(plan, indent=2))
        return
    if not architecture:
        raise RuntimeError('A current real CatBoost acceptance receipt is required for this entry')
    if args.route == 'B':
        path = _resolve_a(base['output_root'], args.route_a)
        config = configure(base, route='B', architecture=architecture, anchor_path=path, anchor_identity={'pending': True})
        config['catboost_execution']['anchor_identity'] = route_a_binding(path, config=config, store=store)
    else:
        config = configure(base, route='A', architecture=architecture)
    validate_config(config)
    if args.action == 'preflight':
        result = preflight_config(config, store, 'full')
        result['technical_acceptance'] = verify_acceptance(config, store)['status']
        if args.destination:
            atomic_json(args.destination, result)
        print(json.dumps(result, indent=2))
        return
    plans = formal_plan(base, store, architecture=architecture, speed=speed)['routes']
    print(json.dumps({route: {k: v for k, v in plan.items() if k != 'catalogs'}
                      for route, plan in plans.items()}, indent=2), flush=True)
    run = CatBoostPipeline(config, store, run_id=args.run_id, resume=args.resume).run(execute=True)
    print('CATBOOST_COMPLETE', args.route, run, export_catboost_run(run, args.destination), flush=True)


if __name__ == '__main__':
    main()
