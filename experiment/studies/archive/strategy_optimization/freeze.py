"""Record the development-selected configuration before fresh-seed confirmation."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

ROOT=Path('experiment/studies/archive/strategy_optimization')


def main():
    target=ROOT/'freeze.json'
    if target.exists():raise FileExistsError('confirmation configuration is already frozen')
    assert json.loads((ROOT/'audit.json').read_text())['complete'],'finish development before freezing'
    reference=json.loads((ROOT/'adult/results/allocation-development.json').read_text())
    fingerprints={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
                  for name in reference['source_sha256']}
    assert fingerprints==reference['source_sha256'],'do not silently change the mechanism after development'
    freeze={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'primary_arm':'graph3','covariance_comparison':'optimized3 versus graph3',
        'arms':['policy','graph3','optimized3','standard3'],
        'rhos':[.0025,.01,.04],'seeds':[10,11,12,13,14],'relation':'bounded',
        'settings':reference['settings'],'source_sha256':fingerprints,
        'rationale':'Development: richer three-way measurements improve both datasets. The 30/10/60 split improves Adult marginal and range errors and reduces several Diabetes range regressions. Covariance optimization alone adds little and interaction-only releases worsen ranges. Choose graph3 as primary, retaining optimized3 to isolate the covariance effect and matched standard3 to separate policy and information gains. No further tuning on confirmation.',
        'development_seeds':[0,1],
        'privacy_scope':'Each run conditional on fixed public encoded schema and policy; bounded total public. Original policy reference keeps 10/45/45. Controlled arms use 30/10/60.',
        'execution':'Seed chunks may run concurrently with separate result paths and JAX caches; no repeated seed cases. Fitting iterations and source are fixed.'}
    target.write_text(json.dumps(freeze,indent=2)+'\n')
    print(target,freeze['frozen_at_utc'])


if __name__=='__main__':main()
