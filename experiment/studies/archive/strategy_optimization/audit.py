"""Audit experiment records, source provenance, accounting, and planned coverage."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import zipfile

ROOT=Path('experiment/studies/archive/strategy_optimization')


def main():
    seen=set()
    counts={}
    freeze=json.loads((ROOT/'freeze.json').read_text()) if (ROOT/'freeze.json').exists() else None
    if freeze:
        assert {name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
                for name in freeze['source_sha256']}==freeze['source_sha256'],'frozen mechanism source changed'
    for path in ROOT.glob('*/results/*.json'):
        doc=json.loads(path.read_text())
        assert doc['dataset_sha256']==hashlib.sha256(Path(f"dataset/{doc['dataset']}.csv").read_bytes()).hexdigest()
        root_csv=Path('../dataset')/f"{doc['dataset']}.csv"
        assert doc['dataset_sha256']==hashlib.sha256(root_csv.read_bytes()).hexdigest()
        snapshot=path.with_suffix('.source.zip')
        if snapshot.exists():
            with zipfile.ZipFile(snapshot) as archive:
                for name,digest in doc['source_sha256'].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest()==digest,(path,name)
        for row in doc['runs']:
            key=(doc['dataset'],doc['phase'],row['relation'],row['rho'],row['seed'],row['arm'])
            assert key not in seen,key
            seen.add(key)
            counts[(doc['dataset'],doc['phase'])]=counts.get((doc['dataset'],doc['phase']),0)+1
            assert len(row['three_way_table_errors'])==math.comb(len(doc['domain']),3)
            assert math.isclose(sum(row['three_way_table_errors'])/len(row['three_way_table_errors']),row['workload_error'],abs_tol=1e-14)
            assert math.isfinite(row['workload_error']) and 0<=row['workload_error']<=2+1e-10
            if row['relation']=='bounded':assert row['workload_tv']==row['workload_error']/2
            assert len(row['selected'])==10
            assert all(set(c)<=set(doc['domain']) for c in row['selected'])
            assert all(math.prod(doc['domain'][n] for n in c)<=doc['settings']['max_three_cells']
                       for c in row['selected'] if len(c)==3)
            ledger=row['diagnostics']['privacy_ledger']
            assert math.isclose(ledger['warm']+ledger['select']+ledger['measure'],row['rho'],abs_tol=1e-14)
            assert ledger['total']==row['rho'] and min(ledger.values())>0
            if row['arm'] in ('standard','policy'):
                shares=(.1,.45,.45)
            else:shares=(doc['settings'].get('warm_share',.1),doc['settings']['selection_share'],
                         1-doc['settings'].get('warm_share',.1)-doc['settings']['selection_share'])
            assert all(math.isclose(ledger[name]/row['rho'],share,abs_tol=1e-12)
                       for name,share in zip(('warm','select','measure'),shares))
            assert all(r['model_mb']<=doc['settings']['max_model_mb']+1e-10
                       for r in row['diagnostics'].get('rounds',[]))
            if 'reused_from' in row:
                origin=json.loads(Path(row['reused_from']).read_text())
                source=next(r for r in origin['runs'] if all(r[k]==row[k] for k in ('rho','seed','arm','relation')))
                assert all(row[k]==v for k,v in source.items())
            elif 'source_sha256' in row:assert row['source_sha256']==doc['source_sha256']
            if doc['phase']=='confirmation':
                assert freeze is not None
                assert doc['source_sha256']==freeze['source_sha256']
                assert doc['settings']==freeze['settings']
                assert row['seed'] in freeze['seeds']
    missing=[]
    for dataset in ('adult','diabetes'):
        for phase,arms in [('development',('standard','policy','graph2','optimized2','graph3','optimized3','standard3','residual3')),
                           ('allocation-development',('policy','graph3','optimized3','standard3'))]:
            for rho,seed,arm in itertools.product((.0025,.04),(0,1),arms):
                key=(dataset,phase,'bounded',rho,seed,arm)
                if key not in seen:missing.append(key)
        if freeze:
            for rho,seed,arm in itertools.product(freeze['rhos'],freeze['seeds'],freeze['arms']):
                key=(dataset,'confirmation','bounded',rho,seed,arm)
                if key not in seen:missing.append(key)
    if (ROOT/'diabetes/results/range-priority-development.json').exists():
        for rho,seed,arm in itertools.product((.0025,.04),(0,1),('graph3','policy')):
            key=('diabetes','range-priority-development','bounded',rho,seed,arm)
            if key not in seen:missing.append(key)
    summary={'records':len(seen),'coverage':[{"dataset":k[0],"phase":k[1],"runs":v} for k,v in sorted(counts.items())],
             'missing_planned':missing,'complete':not missing,
             'checks':'unique seed cases; dataset hashes; archived source hashes; workload denominators; TV; clique caps; model caps; privacy ledgers; reused provenance; frozen confirmation'}
    (ROOT/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    if missing:raise SystemExit('planned runs remain incomplete')


if __name__=='__main__':main()
