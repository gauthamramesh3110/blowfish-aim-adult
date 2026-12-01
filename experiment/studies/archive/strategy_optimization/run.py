"""Run checkpointed matched-budget strategy experiments on the full datasets."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import zipfile

import jax
import numpy as np

from experiment.evaluation import metrics
from experiment.mechanism import aim, pgm, projection
from experiment.studies import sweep


ROOT = Path('experiment/studies/archive/strategy_optimization')
ARMS = ('standard', 'policy', 'graph2', 'optimized2', 'graph3', 'optimized3', 'standard3', 'residual3')


def evaluate(true, model, domain, relation):
    errors, cliques = [], domain.three_way()
    projector = projection.Projector(model, domain)
    for clique in cliques:
        errors.append(float(np.abs(true.marginal(clique)
                                   - projector(clique)).sum() / true.total))
    ordered = np.array([any(name in domain.ordered for name in cl) for cl in cliques])
    values = np.asarray(errors)
    ranges, normalized = {}, {}
    for name in domain.ordered:
        ranges[name] = metrics.range_by_stratum(true, model, name, domain)
        normalized[name] = {k: v / true.total for k, v in ranges[name].items()}
    return {'workload_error': float(values.mean()),
            'workload_tv': float(values.mean() / 2) if relation == 'bounded' else None,
            'three_way_median': float(np.median(values)),
            'three_way_p90': float(np.quantile(values, .9)),
            'three_way_worst': float(values.max()),
            'three_way_ordered': float(values[ordered].mean()) if ordered.any() else None,
            'three_way_categorical': float(values[~ordered].mean()) if (~ordered).any() else None,
            'three_way_table_errors': errors, 'range_error': ranges,
            'range_normalized': normalized}


def main(args):
    true, domain, thresholds = sweep.load_dataset(args.dataset)
    rhos, seeds, arms = args.rhos, args.seeds, args.arms
    path = Path(args.out) if args.out else ROOT / args.dataset / 'results' / f'{args.phase}.json'
    fingerprint = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                   for name in ['experiment/mechanism/strategy.py',
                                'experiment/mechanism/optimized_aim.py',
                                'experiment/mechanism/aim.py',
                                'experiment/mechanism/pgm.py',
                                'experiment/mechanism/projection.py',
                                'experiment/mechanism/model_guard.py',
                                'experiment/studies/archive/strategy_optimization/run.py']}
    dataset_path = Path(f'dataset/{args.dataset}.csv')
    settings = {'rounds': 10, 'iters': args.iters, 'max_three_cells': args.max_three_cells,
                'max_model_mb': args.max_model_mb, 'range_guard': args.range_guard,
                'range_weight': args.range_weight, 'selection_share': args.selection_share}
    settings['warm_share'] = args.warm_share
    template = {'study': 'strategy_optimization', 'phase': args.phase,
                **sweep.metadata(domain, thresholds), 'rows': int(true.total),
                'dataset_sha256': hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
                'source_sha256': fingerprint, 'settings': settings,
                'environment': {'python': platform.python_version(), 'jax': jax.__version__,
                                'numpy': np.__version__, 'platform': platform.platform()},
                'three_way_cliques': [list(c) for c in domain.three_way()],
                'grid': {'rho': rhos, 'seeds': seeds, 'arms': arms, 'relation': args.relation},
                'runs': []}
    if path.exists() and not args.resume:
        raise FileExistsError(f'refusing to overwrite existing results: {path}')
    result = sweep.start(path, template, args.resume)
    snapshot = path.with_suffix('.source.zip')
    if not snapshot.exists():
        with zipfile.ZipFile(snapshot,'w',zipfile.ZIP_DEFLATED) as archive:
            for name in fingerprint:
                archive.write(name,name)
            for name in ['experiment/studies/archive/strategy_optimization/PROTOCOL.md',
                         'experiment/studies/archive/strategy_optimization/requirements-lock.txt']:
                archive.write(name,name)
    elsewhere = set()
    if args.skip_existing:
        for other in path.parent.glob('*.json'):
            if other.resolve()==path.resolve():continue
            document=json.loads(other.read_text())
            if document['phase']==args.phase:
                elsewhere.update((row['rho'],row['seed'],row['arm'],row['relation'])
                                 for row in document['runs'])
    # Randomized order within each seed/budget block; fixed public ordering seed.
    cases = []
    order_rng = np.random.default_rng(20261012)
    for rho, seed in itertools.product(rhos, seeds):
        block = [{'rho': rho, 'seed': seed, 'arm': arm, 'relation': args.relation}
                 for arm in arms]
        order_rng.shuffle(block)
        cases.extend(block)
    for case in cases:
        key = lambda row: (row['rho'], row['seed'], row['arm'], row['relation'])
        if key(case) in elsewhere or any(key(row) == key(case) for row in result['runs']):
            continue
        print('START', args.dataset, case, flush=True)
        started = time.perf_counter()
        reused = None
        if args.reuse_baselines and case['arm'] in ('standard','policy'):
            for other in path.parent.glob('*.json'):
                if other.resolve()==path.resolve():continue
                document=json.loads(other.read_text())
                if document['phase']!='development':continue
                reused=next((row for row in document['runs'] if key(row)==key(case)),None)
                if reused is not None:
                    reused={**reused,'reused_from':str(other)}
                    break
        if reused is not None:
            result['runs'].append(reused)
            sweep.save(path,result)
            print('REUSED',case,flush=True)
            continue
        if case['arm'] in ('standard', 'policy'):
            model, selected = aim.run(true, domain, thresholds, case['rho'], case['seed'],
                                      relation=args.relation, measurement=case['arm'],
                                      iters=args.iters, fast_projection=True)
            diagnostics = {'privacy_ledger': {'warm': .1 * case['rho'],
                           'select': .45 * case['rho'], 'measure': .45 * case['rho'],
                           'total': case['rho']}}
        else:
            model, selected, diagnostics = aim.run_optimized(
                true, domain, thresholds, case['rho'], case['seed'], relation=args.relation,
                optimized=case['arm'].startswith('optimized') or case['arm']=='residual3',
                three_way=case['arm'].endswith('3'),
                measurement='standard' if case['arm']=='standard3' else 'policy',
                residual=case['arm']=='residual3', **settings)
        mechanism_seconds = time.perf_counter() - started
        outcome = evaluate(true, model, domain, args.relation)
        row = {**case, **outcome, 'source_sha256':fingerprint,
               'selected': [list(c) for c in selected],
               'unique_cliques': len(set(selected)),
               'three_way_selections': sum(len(c) == 3 for c in selected),
               'mechanism_seconds': mechanism_seconds,
               'total_seconds': time.perf_counter() - started, 'diagnostics': diagnostics}
        result['runs'].append(row)
        sweep.save(path, result)
        print('DONE', args.dataset, case, 'L1', round(row['workload_error'], 6),
              'seconds', round(row['total_seconds'], 1), flush=True)
        del model
        jax.clear_caches()
    print('COMPLETE', path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['adult', 'diabetes'], required=True)
    parser.add_argument('--phase', default='smoke')
    parser.add_argument('--out')
    parser.add_argument('--rhos', type=float, nargs='+', default=[.04])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=list(ARMS))
    parser.add_argument('--relation', choices=['bounded', 'unbounded'], default='bounded')
    parser.add_argument('--iters', type=int, default=1000)
    parser.add_argument('--max-three-cells', type=int, default=256)
    parser.add_argument('--max-model-mb', type=float, default=32)
    parser.add_argument('--range-guard', type=float, default=1.1)
    parser.add_argument('--range-weight', type=float, default=.15)
    parser.add_argument('--selection-share', type=float, default=.45)
    parser.add_argument('--warm-share', type=float, default=.1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--reuse-baselines', action='store_true')
    main(parser.parse_args())
