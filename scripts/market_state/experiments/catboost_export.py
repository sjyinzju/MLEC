"""Small, fully inventoried result export; fitted assets stay in their run directories."""
from pathlib import Path
import json
from zipfile import ZIP_DEFLATED, ZipFile

from ..models.catboost_model import TECHNICAL_PURPOSE
from ..release import file_hash
from .artifacts import (_atomic_writer, _cleanup_temporary, _replace_with_retry, _temporary_file,
                        atomic_json, exclusive_run, native_path, read_json)
from .forest_export import _recover_receipt


def _products(root):
    for name in ('manifest.json', 'selection.lock.json', 'config.resolved.yaml', 'environment.json',
                 'preflight.json', 'tasks.parquet', 'report.md'):
        yield root / name
    for stage in ('development', 'test'):
        yield root / stage / 'report_manifest.json'
        if stage == 'development':
            yield root / stage / 'report.md'
        yield root / stage / 'selection/assignments.json'
        if stage == 'development':
            yield root / stage / 'selection/search.json'
        for folder in ('losses', 'metrics'):
            yield from sorted((root / stage / folder).glob('*.parquet'))
    for relative in ('tables', 'figures', 'development/tables', 'development/figures'):
        yield from sorted(p for p in (root / relative).iterdir() if p.is_file())
    yield from sorted((root / 'anchors/oof').glob('*/*/manifest.json'))


def export_catboost_run(run, destination=None):
    root = native_path(run)
    archive = native_path(destination or root.with_name(root.name + '_core.zip'))
    if archive.suffix.lower() != '.zip' or archive.is_relative_to(root):
        raise ValueError('Choose a ZIP path outside the CatBoost run directory')
    receipt_path = archive.with_suffix('.zip.json')
    with exclusive_run(root):
        manifest = read_json(root / 'manifest.json')
        if (manifest['model'] != 'catboost' or manifest['purpose'] not in ('RESEARCH', TECHNICAL_PURPOSE)
                or manifest['state'] != 'EXPERIMENT_COMPLETE'):
            raise ValueError('Export requires a completed CatBoost run')
        lock = file_hash(root / 'selection.lock.json')
        if manifest['lock_hash'] != lock:
            raise RuntimeError('CatBoost run lock changed')
        reports = {}
        for stage in ('development', 'test'):
            report_path = root / stage / 'report_manifest.json'
            report = read_json(report_path)
            if (report['run_id'], report['lock_hash'], report['purpose']) != (
                    manifest['run_id'], lock, manifest['purpose']):
                raise RuntimeError('Report is not bound to the CatBoost run and lock')
            for name, expected in report['metrics_sha256'].items():
                if file_hash(root / stage / 'metrics' / name) != expected:
                    raise RuntimeError('CatBoost report metrics changed: ' + name)
            reports[stage] = file_hash(report_path)
        paths = list(_products(root))
        inventory = {(Path(root.name) / p.relative_to(root)).as_posix(): file_hash(p) for p in paths}
        config = read_json(root / 'config.resolved.yaml')
        identity = dict(run_id=manifest['run_id'], purpose=manifest['purpose'], versions=manifest['versions'],
                        lock_sha256=lock, report_manifests=reports)
        archive.parent.mkdir(parents=True, exist_ok=True)
        with _atomic_writer(archive):
            if archive.is_file():
                receipt = _recover_receipt(archive, root, identity)
                with ZipFile(archive) as src:
                    index = json.loads(src.read(root.name + '/EXPORT_MANIFEST.json'))
                    if index['files'] != inventory:
                        raise FileExistsError('Core results changed. Use an explicit new result archive path.')
            else:
                temporary = _temporary_file(archive)
                try:
                    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True) as out:
                        for arcname, path in zip(inventory, paths):
                            out.write(path, arcname)
                        out.writestr(root.name + '/EXPORT_MANIFEST.json', json.dumps(dict(
                            identity=identity, files=inventory,
                            archive_scope='core reports, scores, forecasts, selection and source attestations',
                            full_inventory_scope='TaskJournal fit-level hashes and OOF checkpoint hashes in the retained run',
                            full_tree_verified=False, route=config['catboost_execution']['route']), indent=2))
                    _replace_with_retry(temporary, archive)
                    receipt = _recover_receipt(archive, root, identity)
                finally:
                    _cleanup_temporary(temporary)
        atomic_json(receipt_path, receipt)
    return archive
