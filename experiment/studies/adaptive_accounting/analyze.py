"""Paired adaptive comparison; pilot outcomes carry no inferential claim."""
import argparse
import json
import numpy as np
from scipy.stats import t
from . import common
from .run import audit_trace


def stats(ratios,infer):
    x=np.log(np.asarray(ratios,dtype=float))
    if not np.isfinite(x).all(): raise ValueError("finite positive errors required")
    ci=None
    if infer:
        half=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
        ci=np.exp([x.mean()-half,x.mean()+half]).tolist()
    return dict(geometric_mean_ratio=float(np.exp(x.mean())),ratio_ci95=ci)


def main(phase="pilot"):
    cfg=common.config();grid=cfg[phase];directory=common.output_dir(phase);summaries=[]
    for dataset in grid["datasets"]:
        folder=directory/dataset
        for rho in grid["rhos"]:
            pairs=[]
            for seed in grid["seeds"]:
                paths=[folder/f"{a}-rho{rho:g}-seed{seed}.json" for a in cfg["arms"]]
                control=folder/f"scalar_refit-rho{rho:g}-seed{seed}.json"
                if not all(p.exists() for p in paths+[control]): continue
                rows=[json.loads(p.read_text()) for p in paths];refit=json.loads(control.read_text())
                assert rows[0]["metadata"]==rows[1]["metadata"]==refit["metadata"]
                assert rows[0]["metadata"]["fingerprint"]==common.fingerprint()
                assert refit["input_sha256"]=={p.name:common.sha(p) for p in paths}
                for a,row in zip(cfg["arms"],rows):
                    assert row["case"]==dict(dataset=dataset,rho=rho,seed=seed,arm=a)
                    audit_trace(row["outcome"]["trace"])
                    ck=row["outcome"]["checkpoint"];assert common.sha(folder/ck["file"])==ck["sha256"]
                a,b=[r["outcome"] for r in rows];errors=[o["metrics"]["workload_error"] for o in (a,b)]
                assert all(np.isfinite(e) and e>0 for e in errors+[refit["scalar_refit_error"]])
                prefix=0
                for x,y in zip(a["trace"]["releases"],b["trace"]["releases"]):
                    if x!=y: break
                    prefix+=1
                pairs.append(dict(seed=seed,scalar_error=errors[0],attribute_error=errors[1],
                    scalar_refit_error=refit["scalar_refit_error"],ratio=errors[1]/errors[0],
                    refit_ratio=refit["attribute_vs_refit_ratio"],
                    scalar_rounds=len(a["trace"]["rounds"]),attribute_rounds=len(b["trace"]["rounds"]),
                    scalar_max_attribute_rho=a["trace"]["accounting"]["max_attribute_rho"],
                    attribute_max_attribute_rho=b["trace"]["accounting"]["max_attribute_rho"],
                    attribute_scalar_rho=b["trace"]["accounting"]["scalar_rho"],common_noisy_release_prefix=prefix,
                    additional_control_iters=refit["additional_fit_iters"]))
            if not pairs: continue
            complete=len(pairs)==len(grid["seeds"])
            primary=dataset==cfg["primary"]["dataset"] and rho==cfg["primary"]["rho"]
            infer=phase=="confirmation" and complete and primary
            s=stats([p["ratio"] for p in pairs],infer);c=stats([p["refit_ratio"] for p in pairs],infer)
            success=(all(x["geometric_mean_ratio"]<=.95 and x["ratio_ci95"][1]<1 for x in (s,c)) if infer else None)
            result=dict(dataset=dataset,rho=rho,complete=complete,primary=primary,pairs=pairs,
                        scalar_comparison=s,refit_comparison=c,practical_primary_success=success,
                        interpretation="single-seed pilot; no inference" if phase=="pilot" else
                        "prespecified primary" if primary else "secondary descriptive only")
            summaries.append(result);print(json.dumps(result,indent=2),flush=True)
    if not summaries: raise FileNotFoundError("no complete current-source pairs and controls")
    common.save(directory/"analysis.json",dict(phase=phase,fingerprint=common.fingerprint(),comparisons=summaries))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--phase",choices=["pilot","confirmation"],default="pilot")
    main(p.parse_args().phase)
