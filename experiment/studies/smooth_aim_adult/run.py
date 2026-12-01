"""Full Adult synthesis sweep with opt-in smooth age measurements; see PROTOCOL.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

ROOT = Path('experiment/studies/smooth_aim_adult')
MODULE = 'experiment.studies.smooth_aim_adult.run'
ARMS = ('haney', 'haney_curvature', 'smooth3_curvature', 'smooth5_curvature')
RHOS = (.01, .0025, .04)
SEEDS = (10, 11, 12, 13, 14)
SETTINGS = dict(iters=1000, max_three_cells=256, max_model_mb=32)
THRESHOLDS = {'age': 1}
SOURCES = ('experiment/mechanism/smooth_aim.py', 'experiment/mechanism/adaptive_aim.py',
    'experiment/mechanism/aim.py', 'experiment/mechanism/pgm.py',
    'experiment/mechanism/policy.py', 'experiment/mechanism/data.py',
    'experiment/mechanism/projection.py', 'experiment/mechanism/model_guard.py',
    'experiment/evaluation/smooth_aim.py',
    'experiment/studies/policy_comparison/adult/encoding.py',
    str(ROOT / 'PROTOCOL.md'), str(ROOT / 'run.py'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def case_path(rho, seed, arm):
    return ROOT / 'results/cases' / f'{arm}-{rho:g}-{seed}.json'


def grid():
    return list(itertools.product(RHOS, SEEDS, ARMS))


def load():
    from experiment.mechanism import data, pgm
    from experiment.studies.policy_comparison.adult import encoding
    records, domain = data.encode(encoding)
    return pgm.dataset(records, domain), domain


def metadata(domain):
    import jax
    import numpy as np
    import scipy
    from importlib.metadata import version
    return dict(dataset='adult', dataset_sha256=digest('dataset/adult.csv'),
        domain=dict(zip(domain.names, domain.sizes)), thresholds=THRESHOLDS,
        encoding={a: list(b) for a, b in zip(domain.names, domain.bins) if b},
        settings=SETTINGS, source_sha256={p: digest(p) for p in SOURCES},
        environment=dict(python=platform.python_version(), numpy=np.__version__,
            scipy=scipy.__version__, jax=jax.__version__, mbi=version('mbi')))


def predictions():
    import math
    from experiment.mechanism import policy, smooth_aim
    true, domain = load()
    candidates = domain.one_way() + domain.two_way() + [cl for cl in domain.three_way()
                  if domain.cells(cl) <= SETTINGS['max_three_cells']]
    nominal = .90 * .01 / (16 * len(domain.names))
    rows = []
    for cl in candidates:
        if 'age' not in cl:
            continue
        base = policy.graph(cl, domain, THRESHOLDS, 'bounded')
        for arm in ARMS[1:]:
            chosen = smooth_aim.plan(cl, domain, tuple(THRESHOLDS.items()), arm, true.total)
            sigma = chosen.sensitivity / math.sqrt(2 * nominal)
            rows.append(dict(clique=list(cl), arm=arm, cells=domain.cells(cl),
                sensitivity=chosen.sensitivity, prior_stddev=chosen.tau,
                warm_sigma=sigma, expected_local_cell_l1=chosen.expected_l1(sigma),
                ratio_to_vanilla_haney_noise=chosen.expected_l1(sigma) / (
                    math.sqrt(2 / math.pi) * base.sensitivity * base.penalty / math.sqrt(2 * nominal))))
    save(ROOT / 'results/public_predictions.json', dict(metadata=metadata(domain),
         rows=rows, note='Public noise surrogate only; unknown reconstruction bias excluded.'))
    print('Saved public sensitivity/noise predictions for', len(rows), 'age-clique/arm combinations.', flush=True)


def fit_cases(cases):
    import jax
    import numpy as np
    import pandas as pd
    from experiment.mechanism import smooth_aim, projection
    from experiment.evaluation.smooth_aim import evaluate, records_projector
    true, domain = load()
    meta = metadata(domain)
    for rho, seed, arm in cases:
        path = case_path(rho, seed, arm)
        case = dict(rho=rho, seed=seed, arm=arm)
        if path.exists():
            previous = json.loads(path.read_text())
            if previous['metadata'] != meta or previous['case'] != case:
                raise ValueError(f'resume metadata mismatch: {path}')
            print('SKIP', case, flush=True)
            continue
        print('START', case, flush=True)
        started = time.perf_counter()
        def progress(row):
            print(f"  round={row['round']} spent={row['rho_spent']:.6g} "
                  f"clique={row['clique']} annealed={row['annealed']}", flush=True)
        model, diagnostics = smooth_aim.run(true, domain, THRESHOLDS, rho, seed,
            kind=arm, progress=progress, **SETTINGS)
        fit_seconds = time.perf_counter() - started
        ledger = diagnostics['rho_warm'] + sum(r['rho_select'] + r['rho_measure'] for r in diagnostics['rounds'])
        np.testing.assert_allclose(ledger, rho, rtol=1e-10)
        if not diagnostics['rounds'][-1]['final_round']:
            raise ValueError('missing terminal round')
        artifact = ROOT / 'models' / path.with_suffix('.npz').name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        arrays = list(model.potentials.arrays.values())
        np.savez_compressed(artifact, total=np.array(true.total),
            cliques=np.array(json.dumps([list(f.domain.attributes) for f in arrays])),
            **{f'potential_{i}': np.asarray(f.values) for i, f in enumerate(arrays)})
        metrics = evaluate(true, projection.Projector(model, domain), domain)
        sample_seed = 2026113000 + seed
        np.random.seed(sample_seed)
        synthetic = model.synthetic_data(rows=int(true.total), method='sample')
        records = np.column_stack([synthetic.to_dict()[a] for a in domain.names])
        assert records.shape == (int(true.total), len(domain.names))
        for i, size in enumerate(domain.sizes):
            assert np.min(records[:, i]) >= 0 and np.max(records[:, i]) < size
        sampled_metrics = evaluate(true, records_projector(records, domain), domain)
        synthetic_path = ROOT / 'synthetic' / path.with_suffix('.csv.gz').name
        synthetic_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records, columns=domain.names).to_csv(synthetic_path, index=False, compression='gzip')
        save(path, dict(metadata=meta, case=case,
            outcome=dict(metrics=metrics, sampled_metrics=sampled_metrics,
                fit_seconds=fit_seconds, seconds=time.perf_counter() - started,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                sampling_seed=sample_seed, synthetic_path=str(synthetic_path),
                model_path=str(artifact), **diagnostics)))
        print(f"DONE {arm} rho={rho:g} seed={seed} cell={metrics['cell_error']:.6f} "
              f"age_range_rmse={metrics['age_range_rmse']:.3f} seconds={time.perf_counter()-started:.0f}", flush=True)
        del model, synthetic, records
        jax.clear_caches()


def launch(index, workers, limit=None):
    env = os.environ.copy()
    env.update(BLOWFISH_JAX_CACHE=f'tmp/smooth-aim-runtime/cache-{index}',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    share = max(1, (os.cpu_count() or workers) // workers)
    command = ['taskset', '-c', f'{index * share}-{(index + 1) * share - 1}',
               sys.executable, '-B', '-m', MODULE, '--worker', str(index), '--workers', str(workers)]
    if limit is not None:
        command += ['--limit', str(limit)]
    log = ROOT / 'logs' / f'worker-{index}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f'Launching worker {index}; log={log}', flush=True)
    with log.open('a', buffering=1) as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(f'Worker {index} finished.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict', action='store_true')
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--sweep', action='store_true')
    mode.add_argument('--worker', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.predict:
        predictions()
    elif args.pilot:
        with ThreadPoolExecutor(max_workers=4) as executor:
            for future in [executor.submit(launch, i, 4, 1) for i in range(4)]:
                future.result()
    elif args.sweep:
        if not (ROOT / 'results/checks.json').exists() or not (ROOT / 'results/public_predictions.json').exists():
            raise RuntimeError('run checks and predictions first')
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for future in [executor.submit(launch, i, args.workers) for i in range(args.workers)]:
                future.result()
    else:
        cases = grid()[args.worker::args.workers]
        fit_cases(cases if args.limit is None else cases[:args.limit])


if __name__ == '__main__':
    main()


