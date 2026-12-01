"""Summarize the optimization control without treating pilot pairs as inference."""
import argparse
import hashlib
import json
from pathlib import Path

from experiment.studies.attribute_accounting import common
from experiment.studies.attribute_accounting.analyze import paired_statistics


def main(phase="pilot"):
    cfg=common.config(); grid=cfg[phase]; directory=common.output_dir(phase)
    primary_file=directory/"analysis.json"
    primary=json.loads(primary_file.read_text(encoding="utf-8"))
    if primary["fingerprint"]!=common.fingerprint(): raise ValueError("mixed study fingerprint")
    script=Path(__file__).with_name("accounting_refit.py")
    script_hash=hashlib.sha256(script.read_bytes()).hexdigest()
    comparisons=[]
    for dataset in grid["datasets"]:
        for rho in grid["rhos"]:
            rows=[]; missing=[]
            for seed in grid["seeds"]:
                folder=directory/dataset
                path=folder/f"scalar_refit-rho{rho:g}-seed{seed}.json"
                if not path.exists():
                    missing.append(seed); continue
                row=json.loads(path.read_text(encoding="utf-8"))
                identity=row["identity"]
                if identity["study_fingerprint"]!=common.fingerprint() or identity["diagnostic_sha256"]!=script_hash:
                    raise ValueError("diagnostic provenance differs")
                for name,digest in identity["inputs_sha256"].items():
                    if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
                        raise ValueError("diagnostic input changed")
                if not row["reused_noisy_transcript_verified"] or any(row[k]!=0 for k in
                   ["additional_measurements","additional_selection","additional_privacy_cost"]):
                    raise ValueError("refit control is not postprocessing only")
                rows.append({"seed":seed,"ratio":row["attribute_vs_refit_ratio"],
                             "scalar_refit_error":row["scalar_refit_error"],
                             "attribute_error":row["attribute_error"],
                             "additional_fit_iters":row["additional_fit_iters"]})
            if not rows: continue
            is_primary=dataset==cfg["primary"]["dataset"] and rho==cfg["primary"]["rho"]
            infer=phase=="confirmation" and not missing and is_primary
            ratio,interval,log=paired_statistics(rows,infer=infer)
            original=next((r for r in primary["comparisons"] if r["dataset"]==dataset and r["rho"]==rho),None)
            supported=(original["practical_primary_success"] and interval[1]<1) if infer and original else None
            comparison={"dataset":dataset,"rho":rho,"pairs":rows,"missing_seeds":missing,
                        "attribute_vs_refit_geometric_ratio":ratio,"ratio_ci95":interval,
                        "new_information_supported":supported,
                        "interpretation":"pilot only; no inference" if phase=="pilot" else
                                         "both controls required for a new-information claim"}
            comparisons.append(comparison)
            print({k:v for k,v in comparison.items() if k!="pairs"})
    if not comparisons: raise FileNotFoundError("no verified refit controls")
    common.save(directory/"refit_analysis.json",{"phase":phase,"fingerprint":common.fingerprint(),
                "diagnostic_source_sha256":script_hash,"comparisons":comparisons})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["pilot","confirmation"],default="pilot")
    main(parser.parse_args().phase)
