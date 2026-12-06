"""Read-only evidence and portability checks. Optional toy fitting writes no old results."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def require(condition,message):
    if not condition: raise RuntimeError(message)


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def local(relative):
    # Historical plotting/PDF manifests were written with Windows separators.
    return ROOT.joinpath(*relative.replace(chr(92),"/").split("/"))


def git(*args): return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def study(folder,adaptive):
    from experiment.mechanism.adaptive_accounting.ledger import audit as adaptive_audit
    from experiment.mechanism.exposure_accounting import audit as fixed_audit
    cases=[]
    for arm in ("scalar","attribute"):
        path=folder/f"{arm}-rho0.01-seed9000.json";row=read(path);o=row["outcome"]
        require(row["case"]==dict(dataset="adult",rho=.01,seed=9000,arm=arm),"wrong case identity")
        (adaptive_audit if adaptive else fixed_audit)(o["trace"]["accounting"])
        for rel,digest in row["metadata"]["source_sha256"].items():
            require(sha(local(rel))==digest,"case source drift: "+rel)
        require(sha(ROOT/"dataset/adult.csv")==row["metadata"]["dataset_sha256"],"case dataset drift")
        if adaptive:
            checkpoint=o["checkpoint"]
            require(sha(folder/checkpoint["file"])==checkpoint["sha256"],"checkpoint hash differs")
            events=o["trace"]["accounting"]["events"];releases=iter(o["trace"]["releases"])
            rounds=iter(o["trace"]["rounds"]);current=None
            for e in events:
                if e["kind"]=="select":
                    current=next(rounds)
                    require(abs(current["epsilon_select"]**2/8-e["rho"])<=1e-14,"selection calibration differs")
                else:
                    r=next(releases)
                    require(r["clique"]==e["clique"],"release scope mismatch")
                    require(abs(r["sensitivity"]**2/(2*r["stddev"]**2)-e["rho"])<=1e-14,"Gaussian calibration differs")
                    if e["kind"]=="measure": require(current["clique"]==e["clique"],"selected scope differs")
            require(next(releases,None) is None and next(rounds,None) is None,"extra trace events")
        cases.append(row)
    require(cases[0]["metadata"]==cases[1]["metadata"],"pair metadata differs")
    with zipfile.ZipFile(folder/"source.zip") as z:
        for rel,digest in cases[0]["metadata"]["source_sha256"].items():
            require(hashlib.sha256(z.read(rel)).hexdigest()==digest,"source ZIP differs: "+rel)
    refit=read(folder/"scalar_refit-rho0.01-seed9000.json")
    hashes={f"{a}-rho0.01-seed9000.json":sha(folder/f"{a}-rho0.01-seed9000.json") for a in ("scalar","attribute")}
    require((refit["input_sha256"] if adaptive else refit["identity"]["inputs_sha256"])==hashes,"refit inputs changed")
    require(refit["additional_privacy_cost"]==0 and refit["additional_measurements"]==0,"refit acquired fresh data")
    require(refit["scalar_state_change"]==0,"refit changed original state")
    return cases,refit


def main(integration=False):
    from experiment.studies.adaptive_accounting import common
    from experiment.studies.attribute_accounting import common as fixed
    state=read(ROOT/"docs/research/HANDOFF_STATE.json")
    require(git("rev-parse","main")==state["main"],"main anchor differs; restore local main from the bundle")
    require(git("rev-parse","archive/aim-research-2026-12-01")==state["archive"],"archive anchor differs")
    subprocess.run(["git","merge-base","--is-ancestor",state["experiment_anchor"],"HEAD"],cwd=ROOT,check=True)
    for rel,digest in state["frozen_sources"].items():
        require(sha(local(rel))==digest,"frozen source differs: "+rel+" (check .gitattributes)")
    require(common.fingerprint()==state["adaptive_fingerprint"],"adaptive source set/fingerprint differs")
    require(fixed.fingerprint()==state["fixed_fingerprint"],"fixed source set/fingerprint differs")
    for group in ("datasets","preserved_reference_files"):
        for rel,digest in state[group].items(): require(sha(local(rel))==digest,"preserved bytes differ: "+rel)
    adaptive=ROOT/"experiment/studies/adaptive_accounting/results/pilot"/state["adaptive_fingerprint"][:12]/"adult"
    old=ROOT/"experiment/studies/attribute_accounting/results/pilot"/state["fixed_fingerprint"][:12]/"adult"
    cases,refit=study(adaptive,True);study(old,False)
    a,b=[r["outcome"] for r in cases];p=state["pilot"]
    require(a["metrics"]["workload_error"]==p["scalar_error"],"scalar result differs")
    require(b["metrics"]["workload_error"]==p["attribute_error"],"attribute result differs")
    require(refit["scalar_refit_error"]==p["refit_error"],"refit result differs")
    require(len(a["trace"]["rounds"])==p["scalar_rounds"] and len(b["trace"]["rounds"])==p["attribute_rounds"],"round counts differ")
    fig=ROOT/"experiment/studies/adaptive_accounting/figures/pilot_484021b8cb10"
    f=read(fig/"manifest.json")
    for rel,digest in f["outputs_sha256"].items(): require(sha(fig/rel)==digest,"figure artifact differs: "+rel)
    require(sha(ROOT/"experiment/diagnostics/adaptive_accounting_figures.py")==f["script_sha256"],"figure script differs from provenance")
    for rel,digest in f["inputs_sha256"].items(): require(sha(local(rel))==digest,"figure input differs")
    pdf=ROOT/"output/pdf/aim_attribute_accounting_simple_report.pdf"
    provenance=read(pdf.with_suffix(".provenance.json"))
    require(sha(pdf)==provenance["pdf_sha256"],"delivered PDF differs")
    require(sha(ROOT/"docs/archive/diagnostics/build_accounting_one_page_report_2026-12-01.py")==provenance["script_sha256"],"original PDF builder differs")
    for rel,digest in provenance["sources_sha256"].items(): require(sha(local(rel))==digest,"PDF source differs")
    report=dict(passed=True,branch=git("branch","--show-current"),head=git("rev-parse","HEAD"),
                python=platform.python_version(),frozen_source_files=len(state["frozen_sources"]),
                frozen_fingerprints="both match",datasets="both match",ledgers="all four cases pass",
                artifacts="source ZIPs, NPZ hashes, refit controls, figures, PDF and draft verified",
                confirmation_started=False,historical_outputs_written=False)
    if integration:
        from experiment.studies.adaptive_accounting.checks import algebra,integration as fit_checks
        report["algebra"]=algebra();report["integration"]=fit_checks()
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--integration",action="store_true")
    args=p.parse_args()
    try: main(args.integration)
    except Exception as exc:
        print("HANDOFF CHECK FAILED: "+str(exc),file=sys.stderr);raise
