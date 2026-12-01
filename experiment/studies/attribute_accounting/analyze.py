"""Analyze matched pairs; pilot summaries never claim statistical success."""
import argparse
import json

import numpy as np
from scipy.stats import t

from experiment.mechanism.exposure_accounting import audit
from experiment.studies.attribute_accounting import common


def paired_statistics(pairs, infer=False):
    """Prespecified paired log-ratio estimand; no inference for a pilot."""
    if not pairs:
        raise ValueError("at least one complete pair is required")
    ratios = np.asarray([p["ratio"] for p in pairs], dtype=float)
    if not np.isfinite(ratios).all() or (ratios <= 0).any():
        raise ValueError("ratios must be positive and finite")
    log = np.log(ratios)
    interval = None
    if infer:
        if len(log) < 2:
            raise ValueError("inference requires at least two pairs")
        half = float(t.ppf(.975, len(log)-1) * log.std(ddof=1) / np.sqrt(len(log)))
        interval = np.exp([log.mean()-half, log.mean()+half]).tolist()
    return float(np.exp(log.mean())), interval, log.tolist()


def main(phase="pilot"):
    cfg=common.config(); grid=cfg[phase]; directory=common.output_dir(phase)
    summaries=[]
    for dataset in grid["datasets"]:
        folder=directory/dataset
        if not folder.exists(): continue
        for rho in grid["rhos"]:
            pairs=[]
            for seed in grid["seeds"]:
                paths=[folder/f"{arm}-rho{rho:g}-seed{seed}.json" for arm in cfg["arms"]]
                if not all(p.exists() for p in paths): continue
                rows=[json.loads(p.read_text(encoding="utf-8")) for p in paths]
                if rows[0]["metadata"]!=rows[1]["metadata"] or rows[0]["metadata"]["fingerprint"]!=common.fingerprint():
                    raise ValueError("mixed pair metadata")
                for arm,row in zip(cfg["arms"],rows):
                    if row["case"]!={"dataset":dataset,"rho":rho,"seed":seed,"arm":arm}:
                        raise ValueError("case key mismatch")
                    audit(row["outcome"]["trace"]["accounting"])
                a,b=[row["outcome"] for row in rows]
                n=len(rows[0]["metadata"]["domain"])+cfg["baseline_rounds"]
                if a["selected"]!=b["selected"][:cfg["baseline_rounds"]] or a["trace"]["release_sha256"]!=b["trace"]["release_sha256"][:n]:
                    raise ValueError("cross-arm prefix mismatch")
                errors=[x["metrics"]["workload_error"] for x in (a,b)]
                if not all(np.isfinite(e) and e>0 for e in errors):
                    raise ValueError("log-ratio analysis requires positive finite errors")
                pairs.append({"seed":seed,"scalar_error":errors[0],"attribute_error":errors[1],
                              "ratio":errors[1]/errors[0],"difference":errors[1]-errors[0],
                              "scalar_rounds":a["trace"]["actual_rounds"],
                              "attribute_rounds":b["trace"]["actual_rounds"],
                              "attribute_max_rho":b["trace"]["accounting"]["max_attribute_rho"],
                              "scalar_fit_seconds":a["fit_seconds"],"attribute_fit_seconds":b["fit_seconds"]})
            if not pairs: continue
            complete=len(pairs)==len(grid["seeds"])
            primary=dataset==cfg["primary"]["dataset"] and rho==cfg["primary"]["rho"]
            ratio,interval,log_values=paired_statistics(
                pairs,infer=phase=="confirmation" and complete and primary)
            summary={"dataset":dataset,"rho":rho,"pairs":pairs,"complete":complete,
                     "primary":primary,"geometric_mean_ratio":ratio,"ratio_ci95":interval,
                     "ratio_of_mean_errors":float(np.mean([p["attribute_error"] for p in pairs])/
                                                  np.mean([p["scalar_error"] for p in pairs])),
                     "median_ratio":float(np.median([p["ratio"] for p in pairs])),
                     "mean_difference":float(np.mean([p["difference"] for p in pairs])),
                     "paired_log_ratios":log_values,
                     "practical_primary_success":(ratio<=1-cfg["primary"]["practical_relative_reduction"] and interval[1]<1)
                         if primary and interval is not None else None,
                     "interpretation":"pilot only; no inference" if phase=="pilot" else
                         "primary prespecified" if primary else "secondary descriptive only"}
            summaries.append(summary)
            print({k:v for k,v in summary.items() if k not in ["pairs","paired_log_ratios"]})
    if not summaries: raise FileNotFoundError("no complete pairs for current source fingerprint")
    common.save(directory/"analysis.json",{"phase":phase,"fingerprint":common.fingerprint(),"comparisons":summaries})
    print("Saved",directory/"analysis.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["pilot","confirmation"],default="pilot")
    main(parser.parse_args().phase)
