"""Match treatment's fit iterations using only scalar's old noisy transcript.

Replay is a public-benchmark convenience: verify byte-identical earlier noisy
releases, retain their pooled measurements, then do only postprocessing.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiment.evaluation import metrics
from experiment.mechanism import aim, pgm
from experiment.mechanism.exposure_accounting import audit
from experiment.studies import sweep
from experiment.studies.attribute_accounting import common


def objective(model, measurements, true, domain):
    loss=0.0
    for clique,state in measurements.items():
        prediction=pgm.project(model,clique,domain)
        prediction=prediction if state.graph is None else state.graph.transform(prediction)
        loss+=float(np.square((prediction.ravel()-state.values.ravel())/state.stddev).sum())
    return loss


def one(dataset,phase,rho,seed):
    cfg=common.config(); folder=common.output_dir(phase)/dataset
    inputs=[folder/f"{arm}-rho{rho:g}-seed{seed}.json" for arm in cfg["arms"]]
    rows=[json.loads(p.read_text(encoding="utf-8")) for p in inputs]
    if rows[0]["metadata"]!=rows[1]["metadata"] or rows[0]["metadata"]["fingerprint"]!=common.fingerprint():
        raise ValueError("pair provenance differs")
    for row in rows: audit(row["outcome"]["trace"]["accounting"])
    a,b=[r["outcome"] for r in rows]
    extra=b["trace"]["actual_rounds"]-a["trace"]["actual_rounds"]
    if extra<0: raise ValueError("treatment has fewer rounds than scalar")
    out=folder/f"scalar_refit-rho{rho:g}-seed{seed}.json"
    script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity={"study_fingerprint":common.fingerprint(),"diagnostic_sha256":script_hash,
              "inputs_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    if out.exists():
        result=json.loads(out.read_text())
        if result["identity"]!=identity: raise ValueError("existing diagnostic differs")
        print("RESUME_REFIT",dataset,rho,seed,flush=True)
        return result
    data_hash=hashlib.sha256((common.ROOT/f"dataset/{dataset}.csv").read_bytes()).hexdigest()
    if data_hash!=rows[0]["metadata"]["dataset_sha256"]:
        raise ValueError("benchmark data changed since the original transcript")
    true,domain,thresholds=sweep.load_dataset(dataset,cfg["policy_owner"])
    fit=pgm.fit; noisy=aim.noisy; saved={}; hashes=[]
    def capture_fit(measurements,n,iters,dom,potentials=None):
        model=fit(measurements,n,iters,dom,potentials=potentials)
        saved["measurements"]=measurements
        return model
    def capture_noisy(*args,**kwargs):
        value=noisy(*args,**kwargs)
        hashes.append(hashlib.sha256(value.tobytes()).hexdigest())
        return value
    print("REPLAY_SCALAR_TRANSCRIPT",dataset,rho,seed,flush=True)
    started=time.perf_counter()
    pgm.fit=capture_fit; aim.noisy=capture_noisy
    try:
        original,selected=aim.run(true,domain,thresholds,rho,seed,
                                 relation="bounded",measurement="policy",
                                 rounds=cfg["baseline_rounds"],iters=cfg["iters"])
    finally:
        pgm.fit=fit; aim.noisy=noisy
    assert [list(cl) for cl in selected]==a["selected"]
    assert hashes==a["trace"]["release_sha256"], "replay did not reuse the exact transcript"
    measurements=saved["measurements"]
    before=objective(original,measurements,true,domain)
    replay_error=metrics.workload_error(true,original,domain)
    print("REPLAY_ERROR_CHECK",replay_error,a["metrics"]["workload_error"],flush=True)
    assert abs(replay_error-a["metrics"]["workload_error"])<1e-10
    original_one_way={cl:pgm.project(original,cl,domain).copy() for cl in domain.one_way()}
    # Fit may update the supplied potentials. Isolate the scalar starting state.
    extra_iters=extra*cfg["iters"]
    refitted=original if extra_iters==0 else fit(measurements,true.total,extra_iters,domain,
                                               potentials=deepcopy(original.potentials))
    state_change=max(float(np.max(np.abs(pgm.project(original,cl,domain)-value)))
                     for cl,value in original_one_way.items())
    assert state_change<1e-10, "postprocessing altered the scalar comparison state"
    after=objective(refitted,measurements,true,domain)
    refit_error=metrics.workload_error(true,refitted,domain)
    result={"identity":identity,"case":{"dataset":dataset,"phase":phase,"rho":rho,"seed":seed},
            "reused_noisy_transcript_verified":True,"additional_measurements":0,
            "additional_selection":0,"additional_privacy_cost":0,
            "additional_fit_iters":extra_iters,"scalar_state_change":state_change,
            "scalar_error":replay_error,"scalar_refit_error":refit_error,
            "attribute_error":b["metrics"]["workload_error"],
            "attribute_vs_refit_ratio":b["metrics"]["workload_error"]/refit_error,
            "fit_objective_before":before,"fit_objective_after":after,
            "seconds_including_replay":time.perf_counter()-started}
    common.save(out,result)
    print("REFIT_CONTROL",result,flush=True)
    return result


def main(dataset="adult",phase="pilot",all_cases=False):
    grid=common.config()[phase]
    if dataset not in grid["datasets"]: raise ValueError("dataset not in phase")
    cases=[(rho,seed) for rho in grid["rhos"] for seed in grid["seeds"]]
    if not all_cases: cases=cases[:1]
    for rho,seed in cases: one(dataset,phase,rho,seed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["adult","diabetes"],default="adult")
    parser.add_argument("--phase",choices=["pilot","confirmation"],default="pilot")
    parser.add_argument("--all",action="store_true",dest="all_cases")
    args=parser.parse_args(); main(args.dataset,args.phase,args.all_cases)
