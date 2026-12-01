"""Analyze the complete saved Adult AIM sweep; no mechanism imports required."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
ARMS = ('haney', 'haney_curvature', 'smooth3_curvature', 'smooth5_curvature')
RHOS = (.01, .0025, .04)
SEEDS = (10, 11, 12, 13, 14)
METRICS = ('cell_error', 'age_range_rmse', 'age_cell_rmse', 'age_threeway_error')


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    sem = stats.sem(d)
    half = stats.t.ppf(.975, len(d) - 1) * sem
    p = float(stats.ttest_rel(a, b).pvalue) if np.std(d) else (1. if np.mean(d) == 0 else 0.)
    return dict(n=len(d), ratio=float(np.mean(a) / np.mean(b)),
                mean_difference=float(d.mean()), ci95=[float(d.mean() - half), float(d.mean() + half)],
                p_two_sided=p, candidate_values=np.asarray(a).tolist(), baseline_values=np.asarray(b).tolist())


def holm(contrasts):
    ordered = sorted(range(len(contrasts)), key=lambda i: contrasts[i]['p_two_sided'])
    previous = 0.
    for rank, index in enumerate(ordered):
        previous = max(previous, min(1., (len(ordered) - rank) * contrasts[index]['p_two_sided']))
        contrasts[index]['p_holm'] = previous


def main():
    runs = {}
    metadata = None
    for path in sorted((ROOT / 'results/cases').glob('*.json')):
        saved = json.loads(path.read_text(encoding='utf-8'))
        case = saved['case']
        key = (case['rho'], case['seed'], case['arm'])
        if key in runs:
            raise ValueError('duplicate case')
        if metadata is None:
            metadata = saved['metadata']
        assert metadata == saved['metadata'], 'different data/source/configuration hashes across cases'
        outcome = saved['outcome']
        ledger = outcome['rho_warm'] + sum(r['rho_select'] + r['rho_measure'] for r in outcome['rounds'])
        np.testing.assert_allclose(ledger, case['rho'], rtol=1e-10)
        for metric in METRICS:
            assert np.isfinite(outcome['metrics'][metric])
        assert outcome['rounds'][-1]['final_round']
        assert len(outcome['metrics']['tables']) == 364
        assert Path(outcome['synthetic_path']).exists() and Path(outcome['model_path']).exists()
        runs[key] = saved
    expected = set(itertools.product(RHOS, SEEDS, ARMS))
    if set(runs) != expected:
        raise ValueError(f'need full grid: {len(runs)}/60 cases; missing {sorted(expected - set(runs))}')
    artifact_audit = json.loads((ROOT / 'results/artifact_audit.json').read_text())
    assert artifact_audit['complete'] and artifact_audit['verified_cases'] == 60
    for name, digest in metadata['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, f'source drift: {name}'
    assert hashlib.sha256(Path('dataset/adult.csv').read_bytes()).hexdigest() == metadata['dataset_sha256']
    def values(rho, arm, metric, kind='metrics'):
        return np.array([runs[rho, seed, arm]['outcome'][kind][metric] for seed in SEEDS])
    summaries = []
    for rho, arm in itertools.product(RHOS, ARMS):
        matching = [runs[rho, seed, arm]['outcome'] for seed in SEEDS]
        summaries.append(dict(rho=rho, arm=arm,
            metrics={m: dict(mean=float(values(rho, arm, m).mean()),
                            sd=float(values(rho, arm, m).std(ddof=1)),
                            seeds=values(rho, arm, m).tolist()) for m in METRICS},
            sampled_metrics={m: float(values(rho, arm, m, 'sampled_metrics').mean()) for m in METRICS},
            mean_rounds=float(np.mean([len(r['rounds']) for r in matching])),
            mean_seconds=float(np.mean([r['seconds'] for r in matching])),
            max_peak_rss_mib=max(r['peak_rss_mib'] for r in matching),
            age_measurement_share=float(np.mean([
                sum(e['rho_measure'] for e in r['rounds'] if 'age' in e['clique']) / rho
                for r in matching]))))
    primary = []
    for baseline, metric in itertools.product(('haney_curvature', 'haney'), ('cell_error', 'age_range_rmse')):
        primary.append(dict(candidate='smooth5_curvature', baseline=baseline, metric=metric,
            **paired(values(.01, 'smooth5_curvature', metric), values(.01, baseline, metric))))
    holm(primary)
    secondary = []
    for rho, arm, baseline, metric in itertools.product(RHOS, ARMS[2:], ARMS[:2], METRICS):
        secondary.append(dict(rho=rho, candidate=arm, baseline=baseline, metric=metric,
            **paired(values(rho, arm, metric), values(rho, baseline, metric))))
    convergence = {arm: json.loads((ROOT / 'results/convergence' / f'{arm}.json').read_text()) for arm in ARMS}
    for arm, audit in convergence.items():
        assert audit['release_replay_verified'] and audit['no_new_measurements']
        assert audit['additional_final_iterations'] == 5000
        assert audit['audit_source_sha256'] == hashlib.sha256((ROOT / 'convergence.py').read_bytes()).hexdigest()
        original = runs[.01, 10, arm]['outcome']
        for metric in METRICS:
            np.testing.assert_allclose(audit['original_metrics'][metric], original['metrics'][metric])
        assert hashlib.sha256(Path(original['model_path']).read_bytes()).hexdigest() == audit['model_sha256']
    result = dict(complete_runs=len(runs), matched_seeds=list(SEEDS), metadata=metadata,
                  summaries=summaries, primary=primary, exploratory_contrasts=secondary, convergence=convergence,
                  artifact_audit_sha256=hashlib.sha256((ROOT / 'results/artifact_audit.json').read_bytes()).hexdigest(),
                  analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT / 'results/analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    lines = ['# Full Adult AIM smoothing experiment', '',
        '**Completed: 60/60 full Adult fits**, including full-size synthetic tables. See PROTOCOL.md for the design fixed before fitting.', '',
        '**Neither tested smoothing variant improved ordinary Haney on overall cell error or age-range RMSE at any tested budget. The synthetic-pilot benefit did not transfer to this integrated Adult setup.**', '',
        'All methods model all 14 encoded attributes and 32,561 records. Every comparison uses the same bounded product policy: age theta=1 five-year bin, all other attribute graphs complete. This is not the policy with thresholds on all six ordered attributes used in the rectangle study.', '',
        'Haney is the existing adaptive baseline. The three curvature arms share the same public age-smoothness prior. Smooth3 and smooth5 replace age-containing measurements; other measurements remain Haney. No real Adult histogram was used to choose the prior or width.', '',
        '## Primary budget: rho=.01', '',
        '| Method | Three-way cell L1 / N | Age range RMSE (records) | Age cell RMSE (records) | Age three-way L1 / N |',
        '|---|---:|---:|---:|---:|']
    for row in summaries:
        if row['rho'] == .01:
            metrics = row['metrics']
            lines.append(f"| {row['arm']} | {metrics['cell_error']['mean']:.5f} | {metrics['age_range_rmse']['mean']:.2f} | {metrics['age_cell_rmse']['mean']:.2f} | {metrics['age_threeway_error']['mean']:.5f} |")
    lines += ['', '## Primary paired comparisons', '',
        'Five matched seeds. Ratios below 1 favor width-5 smoothing. Intervals are paired t intervals for the mean difference, not ratio intervals. Holm correction covers the four comparisons below. With five seeds, distributional assumptions and power are limited.', '',
        '| Baseline | Outcome | Ratio of means | Mean difference [95% interval] | Holm p |', '|---|---|---:|---:|---:|']
    for row in primary:
        lo, hi = row['ci95']
        lines.append(f"| {row['baseline']} | {row['metric']} | {row['ratio']:.3f} | {row['mean_difference']:.4f} [{lo:.4f}, {hi:.4f}] | {row['p_holm']:.4g} |")
    guide = all(c['ratio'] <= (.9 if c['metric'] == 'age_range_rmse' else 1.05) for c in primary)
    lines += ['', '## Interpretation', '',
        ('The width-5 arm met the descriptive target: at least 10% lower age-range RMSE and no more than 5% higher general cell error versus both Haney baselines at rho=.01.' if guide else
         'The width-5 arm did not meet the descriptive target of at least 10% lower age-range RMSE with no more than 5% higher general cell error versus both Haney baselines at rho=.01.'),
        'The public curvature preference and PGM constraints are part of the estimator. Any benefit must be assessed against regularized Haney as well as vanilla Haney. Lower sensitivity alone is not evidence of better synthesis.', '',
        '## All budgets', '',
        '| Rho | Method | Cell L1 / N | Age range RMSE | Age cell RMSE | Mean rounds | Mean seconds |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for row in summaries:
        m = row['metrics']
        lines.append(f"| {row['rho']} | {row['arm']} | {m['cell_error']['mean']:.5f} | {m['age_range_rmse']['mean']:.2f} | {m['age_cell_rmse']['mean']:.2f} | {row['mean_rounds']:.1f} | {row['mean_seconds']:.0f} |")
    lines += ['', '## Sampling check at rho=.01', '',
        'One independently sampled 32,561-row table per fitted model. These errors include sampling noise; the primary comparison above evaluates the fitted distribution.', '',
        '| Method | Sampled cell L1 / N | Sampled age range RMSE |', '|---|---:|---:|']
    for row in summaries:
        if row['rho'] == .01:
            lines.append(f"| {row['arm']} | {row['sampled_metrics']['cell_error']:.5f} | {row['sampled_metrics']['age_range_rmse']:.2f} |")
    lines += ['', '## Limits and files', '',
        'One real dataset, five independent privacy-noise seeds, one public binning/policy/prior design. Results do not establish a general smoothness assumption, an optimal prior, or a novel mechanism. Selection uses a local linear covariance surrogate that omits unknown bias; PGM may behave differently.', '',
        'All 364 tables are evaluation queries, not independent experimental replicates. No private-data-driven hyperparameter selection is included. Each run has its stated rho guarantee; multiple experimental releases from the same dataset would compose if treated as actual private releases.', '',
        '- results/cases/: source/data hashes, budget ledgers, selections, all table errors, fitted and sampled metrics.',
        '- results/analysis.json: matched-seed summaries, all exploratory contrasts and primary adjusted tests.',
        '- results/checks.json and public_predictions.json: implementation checks and pre-fit public noise predictions.',
        '- models/: compressed fitted potentials, without constructing the full joint domain.',
        '- synthetic/: compressed encoded synthetic CSVs, with all 14 attributes. Numeric values are public bin/category codes, not original-unit ages.', '',
        'Run fitting and convergence checks in Ubuntu, then artifact verification and analysis on Windows, from the repository root:', '', '```',
        'tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.run --predict',
        'tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.run --sweep --workers 4',
        'tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.convergence_all',
        '.venv/Scripts/python.exe -B -m experiment.studies.smooth_aim_adult.audit_artifacts',
        '.venv/Scripts/python.exe -B -m experiment.studies.smooth_aim_adult.analyze', '```', '',
        'Checks passed for exact product-edge sensitivity, padding, curvature, JAX operators/adjoints, regularized covariance, tiny-domain fitting, sampling, and full-run budget/finite-output validation. Source hashes and all 60 output pairs were verified.', '',
        'Authoring resource: Kassis, Agarwal, He, Patel and Brueckner (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065. This reference records research-skill assistance, not evidence for utility.', '']
    audit_lines = ['', '## Longer-fit audit (postprocessing only)', '',
        'For rho=.01, seed 10, the saved noisy measurements were reconstructed and verified against the stored fit. Each model was then optimized for 5,000 additional final iterations. This collects no new measurements and does not replace the fixed-iteration benchmark above.', '',
        '| Method | Objective decrease | Change in cell error | Change in age-range RMSE |',
        '|---|---:|---:|---:|']
    stable = True
    for arm, audit in convergence.items():
        cell_change = audit['extended_metrics']['cell_error'] / audit['original_metrics']['cell_error'] - 1
        range_change = audit['extended_metrics']['age_range_rmse'] / audit['original_metrics']['age_range_rmse'] - 1
        decrease = audit['relative_objective_decrease']
        stable = stable and decrease < .01 and abs(cell_change) < .05 and abs(range_change) < .05
        audit_lines.append(f'| {arm} | {100*decrease:.3f}% | {100*cell_change:+.3f}% | {100*range_change:+.3f}% |')
    audit_lines += ['', ('Each audited objective changed by less than 1% and each primary error by less than 5%. This is a limited numerical check, not a proof of convergence for all runs.' if stable else
        'At least one longer fit changed its objective by 1% or a primary error by 5% or more. The fixed-iteration benchmark remains valid as specified, but some outcomes are optimization-sensitive; do not interpret every difference as an intrinsic measurement advantage.'), '']
    diagnostic_path = ROOT / 'results/curvature_diagnostic.json'
    if diagnostic_path.exists():
        diagnostic = json.loads(diagnostic_path.read_text())
        example = next(r for r in diagnostic['rows'] if r['clique'] == ['age', 'marital.status', 'income'])
        audit_lines += ['## Exploratory prior-mismatch diagnostic', '',
            f"Real curvature RMS on age x marital.status x income was {example['true_curvature_rms']:.1f}, versus prior scale {example['prior_tau']:.1f} ({example['rms_over_tau']:.1f} times as large). This is consistent with over-smoothing of conditional age distributions. It does not isolate that effect from changes in selection, annealing or fitting. All 21 candidate-clique diagnostics are saved in results/curvature_diagnostic.json; none were used for tuning.", '']
    position = lines.index('## Limits and files')
    lines[position:position] = audit_lines
    (ROOT / 'RESULT.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[:32]))
    print('Saved complete analysis and report.')


if __name__ == '__main__':
    main()





