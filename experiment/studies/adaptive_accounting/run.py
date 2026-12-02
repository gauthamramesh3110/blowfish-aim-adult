"""Run paired adaptive AIM fits with immutable provenance and reusable DP state."""
import argparse
from copy import deepcopy
import importlib.metadata
import json
import os
import platform
import resource
import time
import traceback
import zipfile
import jax
import numpy as np
from experiment.mechanism import aim,pgm
from experiment.mechanism.adaptive_accounting import core
from experiment.mechanism.adaptive_accounting.ledger import audit
from experiment.mechanism.adaptive_accounting.reference.projection import Projector
from experiment.evaluation.results import RANGE_STRATA
from experiment.studies import sweep
from . import common,checkpoint


def versions():
    out=dict(python=platform.python_version(),platform=platform.platform(),jax_device=str(jax.devices()[0]),
             cpu_affinity=sorted(os.sched_getaffinity(0)),
             environment={k:os.environ.get(k) for k in ("PYTHONHASHSEED","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")})
    for name in ("numpy","scipy","jax","jaxlib","private-pgm","mbi"):
        try: out[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    return out


def evaluate(true,model,domain):
    project=Projector(model,domain)
    tables=[dict(clique=list(cl),error=float(np.abs(true.marginal(cl)-project(cl)).sum()/true.total))
            for cl in domain.three_way()]
    ranges={}
    for a in domain.ordered:
        d=np.r_[0,np.cumsum(project((a,))-true.marginal((a,)))]
        lo,hi=np.triu_indices(len(d),k=1);err=np.abs(d[hi]-d[lo]);width=hi-lo
        ranges[a]={label:float(err[(width>=low)&(width<=high)].mean())
                   for label,low,high in RANGE_STRATA if ((width>=low)&(width<=high)).any()}
    return dict(workload_error=float(np.mean([r["error"] for r in tables])),three_way_tables=tables,
                one_way_error={a:float(np.abs(project((a,))-true.marginal((a,))).sum()/true.total)
                               for a in domain.names},range_error=ranges)


def audit_trace(info):
    result=audit(info["accounting"])
    events=info["accounting"]["events"]
    releases=iter(info["releases"]);rounds=iter(info["rounds"])
    current=None
    for event in events:
        if event["kind"]=="select":
            current=next(rounds)
            assert abs(current["epsilon_select"]**2/8-event["rho"])<1e-12*info["accounting"]["rho"]
            assert abs(current["rho_select"]-event["rho"])<1e-14
        else:
            release=next(releases)
            assert release["clique"]==event["clique"]
            cost=release["sensitivity"]**2/(2*release["stddev"]**2)
            assert abs(cost-event["rho"])<1e-12*info["accounting"]["rho"]
            if event["kind"]=="measure":
                assert current["clique"]==event["clique"]
                assert abs(current["rho_measure"]-event["rho"])<1e-14
    assert next(releases,None) is None and next(rounds,None) is None
    return dict(**result,noise_calibration_verified=True)


def scalar_parity(true,domain,thresholds,rho,seed,cfg,model,info):
    noisy=aim.noisy;captured=[]
    def capture(*args,**kwargs):
        values=noisy(*args,**kwargs);captured.append(core.digest(values));return values
    aim.noisy=capture
    try:
        ref,old=core.load().run(true,domain,thresholds,rho,seed,iters=cfg["iters"],
                              max_three_cells=cfg["max_three_cells"],max_model_mb=cfg["max_model_mb"])
    finally: aim.noisy=noisy
    assert captured==[x["sha256"] for x in info["releases"]],"reference noisy releases differ"
    assert len(old["rounds"])==len(info["rounds"])
    for new,event in zip(info["rounds"],old["rounds"]):
        for field,value in event.items(): assert new[field]==value,(field,new[field],value)
    a,b=Projector(ref,domain),Projector(model,domain)
    largest=max(float(np.max(np.abs(a(cl)-b(cl)))) for cl in domain.one_way()+domain.two_way()+domain.three_way())
    assert largest<1e-8,largest
    # Independent check of NumPy projection against PGM on real-data sentinels.
    sentinels=domain.one_way()+domain.three_way()[::max(1,len(domain.three_way())//5)]
    projection_diff=max(float(np.max(np.abs(b(cl)-pgm.project(model,cl,domain)))) for cl in sentinels)
    assert projection_diff<1e-7,projection_diff
    return dict(passed=True,noisy_releases_equal=True,round_events_equal=True,
                max_absolute_marginal_difference=largest,projection_reference_max_difference=projection_diff)


def objective(model,measurements,domain):
    project=Projector(model,domain);loss=0.
    for cl,s in measurements.items():
        prediction=s.graph.transform(project(cl))
        loss+=float(np.square((prediction.ravel()-s.values.ravel())/s.stddev).sum())
    return loss


def refit_control(folder,rho,seed,true,domain,thresholds,cfg,metadata):
    inputs=[folder/f"{arm}-rho{rho:g}-seed{seed}.json" for arm in cfg["arms"]]
    if not all(p.exists() for p in inputs): return
    rows=[json.loads(p.read_text()) for p in inputs]
    assert all(row["metadata"]==metadata for row in rows)
    identity={p.name:common.sha(p) for p in inputs}
    output=folder/f"scalar_refit-rho{rho:g}-seed{seed}.json"
    if output.exists():
        saved=json.loads(output.read_text());assert saved["input_sha256"]==identity
        return
    a,b=[r["outcome"] for r in rows]
    path=folder/a["checkpoint"]["file"]
    assert common.sha(path)==a["checkpoint"]["sha256"]
    model,measurements=checkpoint.load(path,domain,thresholds)
    scalar_error=evaluate(true,model,domain)["workload_error"]
    assert scalar_error==a["metrics"]["workload_error"]
    before=objective(model,measurements,domain)
    extra=max(0,len(b["trace"]["rounds"])-len(a["trace"]["rounds"]))*cfg["iters"]
    original=Projector(model,domain);before_one={cl:original(cl).copy() for cl in domain.one_way()}
    started=time.perf_counter()
    refitted=model if extra==0 else pgm.fit(measurements,true.total,extra,domain,potentials=deepcopy(model.potentials))
    new=Projector(model,domain)
    change=max(float(np.max(np.abs(new(cl)-v))) for cl,v in before_one.items())
    assert change==0,change
    error=evaluate(true,refitted,domain)["workload_error"]
    result=dict(metadata=metadata,input_sha256=identity,additional_fit_iters=extra,
                scalar_state_change=change,additional_measurements=0,additional_selection=0,
                additional_privacy_cost=0,checkpoint_reused=True,scalar_error=scalar_error,
                scalar_refit_error=error,attribute_error=b["metrics"]["workload_error"],
                attribute_vs_refit_ratio=b["metrics"]["workload_error"]/error,
                fit_objective_before=before,fit_objective_after=objective(refitted,measurements,domain),
                seconds=time.perf_counter()-started)
    common.save(output,result)
    print("REFIT_CONTROL",{k:v for k,v in result.items() if k not in ("metadata","input_sha256")},flush=True)


def main(dataset="adult",phase="pilot",arms=None):
    common.assert_baseline_unchanged()
    cfg=common.config();grid=cfg[phase];arms=arms or cfg["arms"]
    if dataset not in grid["datasets"] or not set(arms)<=set(cfg["arms"]): raise ValueError("invalid grid")
    true,domain,thresholds=sweep.load_dataset(dataset,cfg["policy_owner"])
    source=common.source_hashes();folder=common.output_dir(phase)/dataset
    metadata=dict(fingerprint=common.fingerprint(),baseline_commit=common.BASE,phase=phase,config=cfg,
                  source_sha256=source,rows=true.total,dataset_sha256=common.sha(common.ROOT/f"dataset/{dataset}.csv"),
                  environment=versions(),**sweep.metadata(domain,thresholds))
    manifest=folder/"manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=metadata: raise ValueError("manifest differs")
    else:
        common.save(manifest,metadata)
        with zipfile.ZipFile(folder/"source.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for rel in source: z.write(common.ROOT/rel,rel)
    print("RESULT_DIRECTORY",folder,flush=True)
    for index,rho in enumerate(grid["rhos"]):
        for seed in grid["seeds"]:
            order=list(arms)
            if (seed+index)%2: order.reverse()
            for arm in order:
                key=f"{arm}-rho{rho:g}-seed{seed}";path=folder/(key+".json")
                case=dict(dataset=dataset,rho=rho,seed=seed,arm=arm)
                if path.exists():
                    saved=json.loads(path.read_text());assert saved["metadata"]==metadata and saved["case"]==case
                    audit_trace(saved["outcome"]["trace"])
                    ck=saved["outcome"]["checkpoint"];assert common.sha(folder/ck["file"])==ck["sha256"]
                    print("RESUME",key,flush=True);continue
                print("START",key,flush=True);started=time.perf_counter()
                def progress(e):
                    print(f" round={e['round']} clique={e['clique']} scalar={e['scalar_rho']:.6g} "
                          f"max_attr={e['max_attribute_rho']:.6g} anneal={e['annealed']} final={e['final_round']}",flush=True)
                try:
                    model,info,measurements=core.run(true,domain,thresholds,rho,seed,mode=arm,iters=cfg["iters"],
                        max_three_cells=cfg["max_three_cells"],max_model_mb=cfg["max_model_mb"],progress=progress)
                    fit_seconds=time.perf_counter()-started
                    check=audit_trace(info)
                    ck=folder/(key+".npz");checkpoint.save(ck,model,measurements)
                    loaded,pooled=checkpoint.load(ck,domain,thresholds)
                    p,q=Projector(model,domain),Projector(loaded,domain)
                    assert all(np.array_equal(p(cl),q(cl)) for cl in domain.three_way())
                    assert all(np.array_equal(s.values,pooled[cl].values) and s.stddev==pooled[cl].stddev
                               for cl,s in measurements.items())
                    parity=scalar_parity(true,domain,thresholds,rho,seed,cfg,model,info) if phase=="pilot" and arm=="scalar" else None
                    if parity: print("ARCHIVE_PARITY",parity,flush=True)
                    outcome=dict(trace=info,audit=check,metrics=evaluate(true,model,domain),fit_seconds=fit_seconds,
                                 total_seconds=time.perf_counter()-started,
                                 process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                                 checkpoint=dict(file=ck.name,sha256=common.sha(ck),roundtrip_exact=True),baseline_parity=parity)
                    common.save(path,dict(metadata=metadata,case=case,outcome=outcome))
                    print("DONE",key,"error",outcome["metrics"]["workload_error"],"rounds",len(info["rounds"]),
                          "seconds",round(fit_seconds,1),flush=True)
                except Exception:
                    common.save(folder/(key+".failure.json"),dict(metadata=metadata,case=case,traceback=traceback.format_exc()))
                    raise
            refit_control(folder,rho,seed,true,domain,thresholds,cfg,metadata)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["adult","diabetes"],default="adult")
    p.add_argument("--phase",choices=["pilot","confirmation"],default="pilot")
    p.add_argument("--arms",nargs="+",choices=["scalar","attribute"])
    a=p.parse_args();main(a.dataset,a.phase,a.arms)
