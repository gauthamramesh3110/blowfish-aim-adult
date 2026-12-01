"""Run the prospective accounting-only pilot or frozen confirmation grid."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import resource
import time
import traceback
import zipfile

import jax
import numpy as np

from experiment.evaluation import metrics
from experiment.mechanism import aim, accounting_aim, pgm
from experiment.mechanism.exposure_accounting import audit
from experiment.studies import sweep
from experiment.studies.attribute_accounting import common


def versions():
    out={"python":platform.python_version(),"platform":platform.platform(),
         "jax_device":str(jax.devices()[0])}
    for name in ("numpy","scipy","jax","jaxlib","private-pgm","mbi"):
        try: out[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    return out


def evaluate(true, model, domain):
    tables=[{"clique":list(cl),"error":float(np.abs(
        true.marginal(cl)-pgm.project(model,cl,domain)).sum()/true.total)}
        for cl in domain.three_way()]
    one_way={cl[0]:float(np.abs(true.marginal(cl)-pgm.project(model,cl,domain)).sum()/true.total)
             for cl in domain.one_way()}
    return {"workload_error":float(np.mean([r["error"] for r in tables])),
            "three_way_tables":tables,"one_way_error":one_way,
            "range_error":{a:metrics.range_by_stratum(true,model,a,domain)
                           for a in domain.ordered}}


def main(dataset="adult",phase="pilot",arms=None):
    common.assert_baseline_unchanged()
    cfg=common.config(); grid=cfg[phase]
    if dataset not in grid["datasets"]:
        raise ValueError("dataset is not part of the frozen phase")
    arms=arms or cfg["arms"]
    if not set(arms) <= set(cfg["arms"]): raise ValueError("unknown arm")
    true,domain,thresholds=sweep.load_dataset(dataset,cfg["policy_owner"])
    out=common.output_dir(phase)/dataset
    source=common.source_hashes()
    metadata={"fingerprint":common.fingerprint(),"baseline_commit":common.BASE,
              "phase":phase,"config":cfg,"source_sha256":source,
              **sweep.metadata(domain,thresholds),"rows":true.total,
              "dataset_sha256":hashlib.sha256((common.ROOT/f"dataset/{dataset}.csv").read_bytes()).hexdigest(),
              "environment":versions()}
    manifest=out/"manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != metadata:
            raise ValueError("existing manifest differs; refusing to mix results")
    else:
        common.save(manifest,metadata)
        with zipfile.ZipFile(out/"source.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for rel in source: z.write(common.ROOT/rel,rel)
    print("RESULT_DIRECTORY",out,flush=True)
    for rho_index,rho in enumerate(grid["rhos"]):
        for seed in grid["seeds"]:
            order=list(arms)
            if (seed+rho_index)%2: order.reverse()
            for arm in order:
                key=f"{arm}-rho{rho:g}-seed{seed}"
                path=out/(key+".json")
                case={"dataset":dataset,"rho":rho,"seed":seed,"arm":arm}
                if path.exists():
                    saved=json.loads(path.read_text(encoding="utf-8"))
                    if saved["metadata"] != metadata or saved["case"] != case:
                        raise ValueError("case provenance differs")
                    audit(saved["outcome"]["trace"]["accounting"])
                    print("RESUME",key,flush=True)
                    continue
                started=time.perf_counter()
                print("START",key,flush=True)
                def progress(event):
                    print(f"  round={event['round']} pair={event['clique']} "
                          f"scalar={event['scalar_rho']:.6g} "
                          f"max_attribute={event['max_attribute_rho']:.6g}",flush=True)
                try:
                    model,selected,trace=accounting_aim.run(
                        true,domain,thresholds,rho,seed,mode=arm,
                        rounds=cfg["baseline_rounds"],iters=cfg["iters"],progress=progress)
                    fit_seconds=time.perf_counter()-started
                    parity=None
                    if phase=="pilot" and arm=="scalar":
                        original,original_selected=aim.run(
                            true,domain,thresholds,rho,seed,relation="bounded",measurement="policy",
                            rounds=cfg["baseline_rounds"],iters=cfg["iters"])
                        if original_selected != selected:
                            raise AssertionError("real-data baseline selections differ")
                        largest=max(float(np.max(np.abs(pgm.project(original,cl,domain)
                                                       -pgm.project(model,cl,domain))))
                                    for cl in domain.one_way()+domain.two_way())
                        if largest > 1e-8:
                            raise AssertionError("real-data baseline predictions differ")
                        parity={"passed":True,"max_absolute_marginal_difference":largest}
                        print("BASELINE_PARITY",parity,flush=True)
                    outcome={"metrics":evaluate(true,model,domain),"selected":[list(cl) for cl in selected],
                             "trace":trace,"audit":audit(trace["accounting"]),
                             "fit_seconds":fit_seconds,"total_seconds":time.perf_counter()-started,
                             "process_peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                             "baseline_parity":parity}
                    common.save(path,{"metadata":metadata,"case":case,"outcome":outcome})
                    print("DONE",key,"error=",outcome["metrics"]["workload_error"],
                          "rounds=",len(selected),"fit_seconds=",round(fit_seconds,1),flush=True)
                except Exception:
                    common.save(out/(key+".failure.json"),{"metadata":metadata,"case":case,
                                "traceback":traceback.format_exc()})
                    raise
            if set(arms)==set(cfg["arms"]):
                pair=[json.loads((out/f"{a}-rho{rho:g}-seed{seed}.json").read_text()) for a in cfg["arms"]]
                n=len(domain.names)+cfg["baseline_rounds"]
                a,b=[x["outcome"] for x in pair]
                if a["selected"] != b["selected"][:cfg["baseline_rounds"]] or (
                    a["trace"]["release_sha256"] != b["trace"]["release_sha256"][:n]):
                    raise AssertionError("cross-arm first-ten prefix differs")
                print("PAIR_PREFIX_VERIFIED",rho,seed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["adult","diabetes"],default="adult")
    parser.add_argument("--phase",choices=["pilot","confirmation"],default="pilot")
    parser.add_argument("--arms",nargs="+",choices=["scalar","attribute"])
    args=parser.parse_args()
    main(args.dataset,args.phase,args.arms)
