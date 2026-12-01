"""Exploratory post-fit check of the fixed prior against real Adult curvature."""
import json
from pathlib import Path
import numpy as np
from experiment.mechanism.data import encode
from experiment.studies.policy_comparison.adult import encoding


def main():
    root=Path('experiment/studies/smooth_aim_adult')
    predictions=json.loads((root/'results/public_predictions.json').read_text())
    records,domain=encode(encoding)
    rows=[]
    seen=set()
    for row in predictions['rows']:
        clique=tuple(row['clique'])
        if clique in seen:
            continue
        seen.add(clique)
        shape=domain.shape(clique)
        axes=[domain.names.index(a) for a in clique]
        index=np.ravel_multi_index(records[:,axes].T,shape)
        histogram=np.bincount(index,minlength=int(np.prod(shape))).reshape(shape)
        curvature=np.diff(histogram,n=2,axis=clique.index('age'))
        rms=float(np.sqrt(np.mean(curvature**2)))
        rows.append(dict(clique=list(clique),true_curvature_rms=rms,
                         prior_tau=row['prior_stddev'],rms_over_tau=rms/row['prior_stddev']))
    (root/'results/curvature_diagnostic.json').write_text(json.dumps(dict(
        exploratory=True,truth_used_only_for_evaluation=True,mechanism_or_tuning_changed=False,
        note='RMS/tau is a diagnostic of this fixed prior, not a formal goodness-of-fit test.',rows=rows),
        indent=2,allow_nan=False)+'\n')
    for row in rows:
        if row['clique'] in (['age'],['age','income'],['age','sex'],['age','marital.status','income']):
            print(row)


if __name__ == '__main__':
    main()
