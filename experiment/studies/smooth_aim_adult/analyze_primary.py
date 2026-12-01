"""Save the preregistered main-budget comparison once its 20 fits are complete."""
import hashlib
import json
from pathlib import Path
from .analyze import ARMS, SEEDS, paired, holm


def main():
    root=Path('experiment/studies/smooth_aim_adult')
    runs=[json.loads(p.read_text()) for p in (root/'results/cases').glob('*.json')]
    pending = len(runs) < 60
    runs={(r['case']['seed'],r['case']['arm']):r for r in runs if r['case']['rho']==.01}
    assert len(runs)==20
    metadata=next(iter(runs.values()))['metadata']
    for row in runs.values():
        assert row['metadata']==metadata
    for source,digest in metadata['source_sha256'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest
    def values(arm,metric):
        return [runs[s,arm]['outcome']['metrics'][metric] for s in SEEDS]
    means={a:{m:sum(values(a,m))/5 for m in ('cell_error','age_range_rmse','age_cell_rmse')}
           for a in ARMS}
    contrasts=[]
    for baseline in ('haney_curvature','haney'):
        for metric in ('cell_error','age_range_rmse'):
            contrasts.append(dict(candidate='smooth5_curvature',baseline=baseline,metric=metric,
                **paired(values('smooth5_curvature',metric),values(baseline,metric))))
    holm(contrasts)
    result=dict(rho=.01,completed_cases=20,matched_seeds=list(SEEDS),means=means,
                primary_contrasts=contrasts,replication_budgets_pending=pending)
    (root/'results/primary_analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Adult AIM: complete main-budget comparison','',
        'All 20 fits at rho=.01 are complete: four methods x five matched seeds. The full experiment has 60 fits; the other two budgets are still running.','',
        '**The earlier smooth-population benefit did not transfer to this full Adult setup.**', '',
        'All 14 encoded attributes and 32,561 records are modeled under the same age-threshold product policy. The three regularized methods share the same fixed public curvature prior.','',
        '| Method | Mean three-way cell error | Age-range RMSE (records) |',
        '|---|---:|---:|']
    for arm in ARMS:
        lines.append(f"| {arm} | {100*means[arm]['cell_error']:.2f}% | {means[arm]['age_range_rmse']:.2f} |")
    lines += ['', 'The cell error is normalized L1 over all 364 three-way tables, not a classification error. Lower is better for both columns. These errors evaluate the fitted distributions; sampled-table error is saved separately.', '',
        '| Width-5 comparison | Outcome | Ratio | Paired mean difference [95% interval] | Holm p |',
        '|---|---|---:|---:|---:|']
    for row in contrasts:
        lo,hi=row['ci95']
        lines.append(f"| vs {row['baseline']} | {row['metric']} | {row['ratio']:.3f} | {row['mean_difference']:.4f} [{lo:.4f}, {hi:.4f}] | {row['p_holm']:.4g} |")
    lines += ['', 'Five independent privacy-noise seeds are the units of comparison. Intervals are paired t intervals; four primary tests use Holm correction. One dataset and five seeds limit generalization.', '',
        'The added prior itself worsened the ordinary Haney result, so this is not a clean failure of every possible smoothing estimator. The result concerns the specified kernel/prior/selection design. Hyperparameters were not retuned using Adult outcomes. See PROTOCOL.md and IMPLEMENTATION.md.', '',
        'The full report and budget replications will be saved as RESULT.md and results/analysis.json once all 60 fits finish.', '',
        'Research-skill acknowledgment: Kassis et al. (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065.', '']
    if not pending:
        lines = [line.replace('the other two budgets are still running.', 'all three budgets are now complete; see RESULT.md.').replace('The full report and budget replications will be saved as RESULT.md and results/analysis.json once all 60 fits finish.', 'The full report and budget replications are saved as RESULT.md and results/analysis.json.') for line in lines]
    (root/'PRIMARY_RESULT.md').write_text('\n'.join(lines),encoding='utf-8')
    for row in contrasts:
        print(row['baseline'],row['metric'],'ratio',round(row['ratio'],4),'CI',row['ci95'],'Holm p',row['p_holm'])
    print('Saved main-budget report; replications are pending.' if pending else 'Saved main-budget report; all 60 cases are complete.')


if __name__=='__main__':
    main()


