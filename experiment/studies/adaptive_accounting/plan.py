"""No-fit grid and retrospective exposure prediction; never rescale old fits."""
import csv
import importlib
import json
import subprocess
from . import common


def prediction():
    archive="78ab1460509d6ab7549bdeb784b0735b8a5bce48"
    encoding=importlib.import_module("experiment.studies.policy_comparison.adult.encoding")
    with (common.ROOT/"dataset/adult.csv").open(newline="") as f:
        names=[a for a in next(csv.reader(f)) if a not in encoding.DROP]
    rows=[]
    for seed in range(10,15):
        rel=f"experiment/studies/rectangle_frontier/results/cases/blowfish-a0-0.01-{seed}.json"
        raw=subprocess.check_output(["git","show",archive+":"+rel],cwd=common.ROOT)
        old=json.loads(raw);o=old["outcome"];rho=old["case"]["rho"]
        exposure=dict.fromkeys(names,o["rho_warm"]/len(names))
        for event in o["rounds"]:
            for a in names: exposure[a]+=event["rho_select"]
            for a in event["clique"]: exposure[a]+=event["rho_measure"]
        largest=max(exposure.values());assert largest<=rho*(1+1e-12)
        import hashlib
        rows.append(dict(seed=seed,archive_source=rel,source_sha256=hashlib.sha256(raw).hexdigest(),
                         scalar_rho=o["rho_used"],attribute_rho=exposure,max_attribute_rho=largest,
                         unused_fraction_at_scalar_stop=1-largest/rho))
    return dict(archive_commit=archive,cases=rows,
                interpretation="Retrospective charges show possible headroom, not achievable utility or permission to rescale an adaptive transcript.")


def main():
    common.assert_baseline_unchanged();cfg=common.config();counts={}
    for phase in ("pilot","confirmation"):
        g=cfg[phase];counts[phase]=len(g["datasets"])*len(g["rhos"])*len(g["seeds"])*len(cfg["arms"])
    result=dict(fingerprint=common.fingerprint(),fit_counts=counts,confirmation_launched=False,
                primary=cfg["primary"],fixed_confirmation="on hold",no_fit=prediction())
    common.save(common.STUDY/"results/no_fit.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
