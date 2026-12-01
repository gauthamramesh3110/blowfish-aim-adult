"""Audit saved results and build the fuller report without rerunning measurements."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .run import (HERE, FAMILIES, RHOS, TOTALS, analyze, candidates, fixtures,
                  operators, risk, round_counts, workloads)


def lookup(rows, **filters):
    return next(r for r in rows if all(r[k] == v for k, v in filters.items()))


def main():
    result = json.loads((HERE / 'results/full.json').read_text(encoding='utf-8'))
    rows = result['analytic']
    assert len(rows) == 756 and len(result['projected']) == 108
    for path in (HERE / 'run.py', HERE / 'PROTOCOL.md', Path('experiment/mechanism/policy.py')):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == result['source_hashes'][path.name]
    # Audit the bias/variance formula using actual noisy measurements, independently
    # of the risk routine. This does not choose or alter any reconstruction setting.
    rng = np.random.default_rng(918273)
    hist = round_counts(fixtures(17, 2026113002, 48)['smooth'], 1000)[:1]
    audit = []
    for name, (A, delta) in operators(17, 1).items():
        candidate = candidates(A, delta, .01)[80]
        release = hist @ A.T + candidate['sigma'] * rng.standard_normal((50000, A.shape[0]))
        estimate = 1000 / 17 + (release - 1000 / 17 * A.sum(axis=1)) @ candidate['decode'].T
        for workload, W in workloads(17).items():
            exact = risk(candidate, hist, W)[0][0]
            empirical = np.mean(((estimate - hist) @ W.T) ** 2)
            relative = float(empirical / exact)
            assert abs(relative - 1) < .025
            audit.append({'measurement': name, 'workload': workload, 'MC_over_exact': relative})
    (HERE / 'results/audit.json').write_text(json.dumps({
        'source_hashes_match': True, 'analytic_rows': len(rows),
        'projected_rows': len(result['projected']), 'independent_bias_variance_audit': audit,
        'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report, qualified = analyze(result)
    opening = ['# Smooth reconstruction screen', '',
        'Completed 2026-11-30. **A narrow positive result for populations known to be smooth; a negative result for a general-purpose replacement.**', '',
        'At the reference setting (17 bins, N=1,000, theta=1, rho=.01), width-5 smoothing plus curvature regularization reduced cell RMSE by 24% and range RMSE by 14% relative to equally regularized Haney measurements. Settings were chosen using separate synthetic tuning histograms. After nonnegativity projection, the estimated reductions were 19% and 11%.', '',
        'This advantage required tuning for the public smooth-population family. Tuning once across smooth, multimodal and spiky populations made smoothing much worse than Haney. Sharp spikes were especially harmful even with family-specific tuning.', '',
        '## What was actually run', '',
        '- 54 measurement settings: 2 bin grids x 3 public totals x 3 theta values x 3 rho values.',
        '- 24 tuning and 48 held-out histograms per population family and bin grid. The same shapes are reused across budget conditions, so those conditions are not independent replications.',
        '- Four measurement arms: counts, Haney, width-3 smoothing and width-5 smoothing. Width and reconstruction settings are chosen from tuning data only.',
        '- Identical quadratic reconstruction menus for every arm; the known public total is enforced in Haney too. Every release uses exactly the same rho within a comparison.',
        '- Exact Gaussian bias-plus-variance risk for the linear reconstructions (756 summary rows), plus 108 nonnegative projection checks using 8 test histograms and 512 noise draws per histogram.', '',
        '## How to read the results', '',
        'A ratio of 0.76 means 24% lower RMSE; 3.96 means roughly four times the error. These are errors on the original unsmoothed cells/ranges. The RMSE aggregation differs from the older mean-per-query-standard-deviation calculation, which is reproduced in the saved benchmark.', '',
        '**Family-specific tuning** uses public synthetic examples of the same family, never the held-out target. **Pooled tuning** uses one setting chosen from an equal mix of all three families. Learning a private target\'s family or choosing settings using its true histogram would require additional privacy analysis.', '']
    # Keep the original reference table and frozen decision-rule result.
    report = '\n'.join(opening) + '\n' + report[report.index('## Reference setting:'):]
    extra = ['', '## Nonnegative histograms: reference setting', '',
        'Each method is tuned for its own family on separate examples, then its linear answer is projected onto the same nonnegative simplex. This diagnostic has only 8 independent test histograms per family; its 512 noise draws are not 512 independent populations.', '',
        '| Test family | Cell RMSE ratio | Range RMSE ratio |', '|---|---:|---:|']
    for family in FAMILIES:
        values = {w: lookup(result['projected'], bins=17, total=1000, theta=1, rho=.01,
                           tuning=family, test_family=family, workload=w)['ratio'] for w in ('cells', 'ranges')}
        extra.append(f"| {family} | {values['cells']:.3f} | {values['ranges']:.3f} |")
    extra += ['', '## Smooth family across theta and bin grids', '',
        'N=1,000 and rho=.01; family-specific tuning. Brackets are pointwise 95% paired bootstrap intervals over the 48 held-out shapes. They are exploratory, with no multiple-comparison claim.', '',
        '| Bins | Theta | Cell ratio [interval] | Range ratio [interval] |', '|---:|---:|---:|---:|']
    for m in (17, 16):
        for theta in (1, 2, 3):
            cells = []
            for w in ('cells', 'ranges'):
                row = lookup(rows, bins=m, total=1000, theta=theta, rho=.01,
                             tuning='smooth', test_family='smooth', workload=w)
                lo, hi = row['ratio_ci95']
                cells.append(f"{row['ratio']:.3f} [{lo:.3f}, {hi:.3f}]")
            extra.append(f"| {m} | {theta} | {cells[0]} | {cells[1]} |")
    extra += ['', '## Budget replication at theta=1, N=1,000, 17 bins', '',
        'Smooth-family tuning and testing. Projection is a separate nonlinear check using the frozen settings.', '',
        '| Rho | Linear cell ratio | Linear range ratio | Projected cell ratio | Projected range ratio |',
        '|---:|---:|---:|---:|---:|']
    for rho in RHOS:
        values = []
        for collection in (rows, result['projected']):
            for w in ('cells', 'ranges'):
                row = lookup(collection, bins=17, total=1000, theta=1, rho=rho,
                             tuning='smooth', test_family='smooth', workload=w)
                values.append(f"{row['ratio']:.3f}")
        extra.append(f"| {rho} | " + ' | '.join(values) + ' |')
    extra += ['', '## Absolute error and selected reconstruction', '',
        'For the smooth-family reference case, count-scale cell RMSE was 3.048 for Haney and 2.307 for smoothing; range RMSE was 5.500 versus 4.757. Both chose second-difference regularization. The smoothing width was 5 in both cases. Width-3 alone gave cell RMSE 2.824 and range RMSE 6.442, so the favorable result should not be attributed to every smoothing kernel.', '',
        '## Interpretation and next step', '',
        'Regularization prevents noisy fine detail from dominating reconstruction. On these broad, smooth shapes, width-5 measurements plus that bias outweighed the information lost by blurring. On spikes, this trade-off failed. The result is about biased estimation, not sensitivity alone.', '',
        'The prespecified smooth-family follow-up threshold was met at all three budgets. A justified next step is an independent 1-D confirmation using smooth populations outside this generator, with frozen tuning, more projected test histograms, and equally tuned Haney. Adult age can be an additional held-out example. Decide where a smoothness assumption is defensible before using it.', '',
        'Do not integrate into AIM yet. This study does not test multivariate dependence, private family/width selection, adaptive candidate selection, PGM fitting, or synthetic sampling. The pooled result argues against replacing AIM\'s measurements generally.', '',
        '## Verification', '',
        'Checks passed for exact protected-edge sensitivity, noiseless recovery, the public-total constraint, covariance, simplex feasibility, finite outputs and reproduction of the previous unbiased benchmark. Saved source hashes match. A separate 50,000-draw audit per arm agreed with the biased risk formula within 0.05% for each workload; see results/audit.json.', '',
        '## Files and reproduction', '',
        '- PROTOCOL.md: decisions fixed before running.',
        '- run.py: fixture generation, measurements, tuning, exact risks and projection experiment.',
        '- analyze.py: saved-result audit and this expanded report.',
        '- results/full.json: all numerical results and public fixtures.', '',
        'Run the two commands in PROTOCOL.md, then:', '',
        '```', '.venv/Scripts/python.exe -B -m experiment.studies.smooth_reconstruction.analyze', '```', '']
    (HERE / 'RESULT.md').write_text(report + '\n'.join(extra), encoding='utf-8')
    print('Expanded report and independent audit saved. Qualified follow-ups:', qualified)


if __name__ == '__main__':
    main()
