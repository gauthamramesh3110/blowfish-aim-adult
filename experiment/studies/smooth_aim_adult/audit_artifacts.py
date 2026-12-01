"""Verify persisted synthetic CSVs and model archives; reuse unchanged audit entries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('experiment/studies/smooth_aim_adult')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    paths=sorted((ROOT/'results/cases').glob('*.json'))
    if not args.partial and len(paths)!=60:
        raise ValueError(f'Need 60 cases; found {len(paths)}')
    target=ROOT/'results/artifact_audit.json'
    previous=json.loads(target.read_text()).get('cases',{}) if target.exists() else {}
    audited={}
    source_digest=digest(Path('dataset/adult.csv'))
    for path in paths:
        row=json.loads(path.read_text());out=row['outcome'];domain=row['metadata']['domain']
        assert row['metadata']['dataset_sha256']==source_digest
        for source,expected in row['metadata']['source_sha256'].items():
            assert digest(Path(source))==expected,f'source drift: {source}'
        csv=Path(out['synthetic_path']);model=Path(out['model_path'])
        stamps=dict(csv_sha256=digest(csv),model_sha256=digest(model),case_sha256=digest(path))
        cached=previous.get(path.name)
        if cached and all(cached[k]==v for k,v in stamps.items()):
            audited[path.name]=cached
            continue
        frame=pd.read_csv(csv,dtype=np.int64)
        assert list(frame.columns)==list(domain)
        assert frame.shape==(32561,14)
        data=frame.to_numpy()
        assert np.all(data.min(axis=0)>=0) and np.all(data.max(axis=0)<np.array(list(domain.values())))
        with np.load(model,allow_pickle=False) as archive:
            assert float(archive['total'])==32561
            cliques=json.loads(str(archive['cliques']))
            for i,clique in enumerate(cliques):
                values=archive[f'potential_{i}']
                assert values.shape==tuple(domain[a] for a in clique)
                assert np.all(np.isfinite(values))
        audited[path.name]=dict(**stamps,rows=len(frame),columns=list(frame.columns),
                               model_cliques=len(cliques),valid_codes=True,finite_potentials=True)
    result=dict(complete=len(paths)==60,verified_cases=len(audited),cases=audited,
                audit_source_sha256=digest(Path(__file__)))
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Persisted artifact audit passed:',len(audited),'cases;',
          sum(v['rows'] for v in audited.values()),'synthetic rows; complete=',result['complete'])


if __name__=='__main__':
    main()
