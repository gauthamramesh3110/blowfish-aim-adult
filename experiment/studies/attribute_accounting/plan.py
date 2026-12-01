"""No-fit exposure audit of the baseline's historical public-benchmark traces."""
import argparse
import json
from pathlib import Path

from experiment.mechanism.exposure_accounting import BudgetPlan, Ledger, audit
from experiment.studies.attribute_accounting import common


def main():
    common.assert_baseline_unchanged()
    report = {"baseline_commit":common.BASE,"kind":"no_fit_diagnostic",
              "note":"Historical selected pairs only; no accuracy or adaptive rescaling claim.",
              "selection_fraction":.45,"datasets":{}}
    for name in common.config()["confirmation"]["datasets"]:
        path = common.ROOT / "experiment/studies/policy_comparison" / name / "results/sweep.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for case in saved["runs"]:
            if case["relation"] != "bounded" or case["measurement"] != "policy":
                continue
            p = BudgetPlan(case["rho"],tuple(saved["domain"]),10)
            scalar, attribute = Ledger(p,"scalar"), Ledger(p,"attribute")
            for ledger in (scalar,attribute):
                for a in p.attributes: ledger.warm(a)
                for cl in case["selected"]:
                    assert ledger.affordable(cl)
                    ledger.selection(); ledger.measurement(cl)
                audit(ledger.summary())
            assert scalar.scalar == p.cap
            peak = max(attribute.exposure.values())
            all_pairs = [(a,b) for i,a in enumerate(p.attributes) for b in p.attributes[i+1:]]
            rows.append({"rho":case["rho"],"seed":case["seed"],
                         "baseline_rounds":len(case["selected"]),
                         "scalar_fraction":scalar.scalar/p.cap,
                         "max_attribute_fraction":peak/p.cap,
                         "bottleneck_attributes":[a for a,v in attribute.exposure.items() if v==peak],
                         "affordable_next_pairs":sum(attribute.affordable(cl) for cl in all_pairs),
                         "selection_only_upper_bound_extra_rounds":(p.cap-peak)//p.select})
        report["datasets"][name]=rows
    out = common.STUDY/"results/no_fit.json"
    common.save(out,report)
    for name,rows in report["datasets"].items():
        primary=[r for r in rows if r["rho"]==.01]
        print({"dataset":name,"historical_runs_audited":len(rows),
               "rho_001_max_attribute_fraction":[round(r["max_attribute_fraction"],4) for r in primary],
               "affordable_next_pairs":[r["affordable_next_pairs"] for r in primary]})
    print("No fits performed ->",out)


if __name__ == "__main__":
    main()
