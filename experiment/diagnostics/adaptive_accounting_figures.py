"""Plot immutable adaptive-pilot traces without changing its frozen source identity.

Run: .venv/Scripts/python.exe -B -m experiment.diagnostics.adaptive_accounting_figures
"""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from PIL import Image

from experiment.mechanism.adaptive_accounting.ledger import audit,decode
from experiment.studies.adaptive_accounting import common

PIN="484021b8cb10a53dd319d7930ec9596639dd0884c5eba36f973d2525fcd7fc65"
BLUE="#0072B2"
ORANGE="#B85C00"
GREEN="#007A57"
STYLE={"scalar":dict(color=BLUE,linestyle="-",marker="s",markersize=3.8,linewidth=2.0),
       "attribute":dict(color=ORANGE,linestyle="--",marker="o",markersize=4.3,
                        markerfacecolor="white",linewidth=2.0)}
LABEL={"scalar":"Scalar accounting","attribute":"Attribute accounting"}


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def table(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def traces(row):
    info=row["outcome"]["trace"];ledger=info["accounting"];audit(ledger)
    names=ledger["names"];rho=ledger["rho"]
    used=dict.fromkeys(names,Fraction(0));scalar=Fraction(0);rows=[];round_index=0
    for event in ledger["events"]:
        units=decode(event["units"]);scalar+=units
        for a in event["clique"]: used[a]+=units
        if event["kind"]=="warm" and event is not ledger["events"][len(names)-1]: continue
        if event["kind"]=="select": continue
        if event["kind"]=="measure": round_index+=1
        if event["kind"]=="warm":
            assert len(rows)==0
        else:
            saved=info["rounds"][round_index-1]
            assert abs(float(scalar)*rho-saved["scalar_rho"])<1e-14
            assert abs(float(max(used.values()))*rho-saved["max_attribute_rho"])<1e-14
        rows.append(dict(arm=row["case"]["arm"],round=round_index,
                         scalar_rho=float(scalar)*rho,max_attribute_rho=float(max(used.values()))*rho,
                         cap=rho,**{f"exposure_{a}":float(v)*rho for a,v in used.items()}))
    assert len(rows)==len(info["rounds"])+1
    return rows


def finish_axes(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#DEDEDE",linewidth=.7)
    ax.set_axisbelow(True)


def export(fig,folder,name,files):
    for fmt in ("png","svg","pdf"):
        path=folder/f"{name}.{fmt}"
        fig.savefig(path,format=fmt,dpi=240,facecolor="white")
        files[path.name]=common.sha(path)
    plt.close(fig)


def main(force=False):
    assert common.fingerprint()==PIN,"frozen pilot sources have changed"
    source=common.STUDY/"results/pilot"/PIN[:12]/"adult"
    inputs={a:source/f"{a}-rho0.01-seed9000.json" for a in ("scalar","attribute")}
    inputs["refit"]=source/"scalar_refit-rho0.01-seed9000.json"
    saved={a:json.loads(p.read_text()) for a,p in inputs.items()}
    assert saved["scalar"]["metadata"]==saved["attribute"]["metadata"]==saved["refit"]["metadata"]
    assert saved["scalar"]["metadata"]["fingerprint"]==PIN
    assert saved["refit"]["input_sha256"]=={inputs[a].name:common.sha(inputs[a]) for a in ("scalar","attribute")}
    data={a:traces(saved[a]) for a in ("scalar","attribute")}
    cap=saved["scalar"]["case"]["rho"]
    assert cap==.01
    folder=common.STUDY/"figures"/f"pilot_{PIN[:12]}"
    stems=("privacy_spending","round_budgets","final_accuracy")
    names=[f"{stem}.{fmt}" for stem in stems for fmt in ("png","svg","pdf")]
    names += ["spending.csv","round_budgets.csv","final_accuracy.csv","manifest.json","README.md"]
    if not force and any((folder/name).exists() for name in names):
        raise FileExistsError("Figure outputs already exist; use --force to replace them")
    folder.mkdir(parents=True,exist_ok=True)
    files={}
    table(folder/"spending.csv",data["scalar"]+data["attribute"])
    rounds=[dict(arm=a,round=e["round"],rho_measure=e["rho_measure"],rho_select=e["rho_select"],
                 final_round=e["final_round"],annealed=e["annealed"])
            for a in ("scalar","attribute") for e in saved[a]["outcome"]["trace"]["rounds"]]
    table(folder/"round_budgets.csv",rounds)
    accuracy=[dict(arm="scalar",label="Scalar",error=saved["scalar"]["outcome"]["metrics"]["workload_error"]),
              dict(arm="scalar_refit",label="Scalar + extra fitting",error=saved["refit"]["scalar_refit_error"]),
              dict(arm="attribute",label="Attribute",error=saved["attribute"]["outcome"]["metrics"]["workload_error"])]
    table(folder/"final_accuracy.csv",accuracy)
    rc={"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":12,"axes.labelsize":11,
        "legend.fontsize":10,"pdf.fonttype":42,"svg.fonttype":"none","axes.titlepad":12}
    with plt.rc_context(rc):
        fig,axes=plt.subplots(1,2,figsize=(11.6,5.4),layout="constrained")
        fig.suptitle("Adult pilot: where the privacy budget goes",fontsize=16,fontweight="bold")
        for ax,field,title in zip(axes,("scalar_rho","max_attribute_rho"),
                ("A  Summed release cost","B  Most-exposed attribute")):
            for a in ("attribute","scalar"):
                x=[r["round"] for r in data[a]];y=[r[field] for r in data[a]]
                ax.plot(x,y,label=LABEL[a],**STYLE[a])
                ax.plot(x[-1],y[-1],marker=STYLE[a]["marker"],color=STYLE[a]["color"],
                        markerfacecolor="white",markersize=7,zorder=6)
            ax.axhline(cap,color="#555555",linestyle=":",linewidth=1.4)
            ax.set(title=title,xlabel="Adaptive round (0 = after warm start)",ylabel="Cumulative cost (rho)",xlim=(-.7,34))
            ax.xaxis.set_major_locator(MultipleLocator(5));finish_axes(ax)
        axes[0].set_ylim(0,.0315);axes[1].set_ylim(0,.012)
        axes[0].text(1,.01055,"Scalar stopping threshold",fontsize=9,color="#444444")
        axes[1].text(1,.01055,"Shared per-attribute cap",fontsize=9,color="#444444")
        axes[0].annotate("25 rounds",(25,.01),xytext=(17,.0155),fontsize=10,color=BLUE,
                         arrowprops=dict(arrowstyle="-",color=BLUE))
        axes[0].annotate("32 rounds",(32,data["attribute"][-1]["scalar_rho"]),xytext=(17,.0275),
                         fontsize=10,color=ORANGE,arrowprops=dict(arrowstyle="-",color=ORANGE))
        axes[1].annotate("56.2% of cap",(25,data["scalar"][-1]["max_attribute_rho"]),xytext=(13,.0071),
                         fontsize=10,color=BLUE,arrowprops=dict(arrowstyle="-",color=BLUE))
        axes[0].legend(loc="upper left",frameon=False)
        fig.supxlabel("Full Adult | rho = 0.01 | seed 9000 | one paired pilot; no uncertainty estimate\n"
                      "Lines join recorded round endpoints; summed cost is not the attribute arm's privacy guarantee.",
                      fontsize=9,color="#444444")
        export(fig,folder,"privacy_spending",files)

        fig,axes=plt.subplots(1,2,figsize=(11.6,5.1),layout="constrained")
        fig.suptitle("Adult pilot: acquisition budgets adapt over rounds",fontsize=16,fontweight="bold")
        for ax,field,title in zip(axes,("rho_measure","rho_select"),
                ("A  Gaussian measurement cost","B  Private selection cost")):
            for a in ("attribute","scalar"):
                rows=[r for r in rounds if r["arm"]==a]
                ax.plot([r["round"] for r in rows],[r[field] for r in rows],label=LABEL[a],**STYLE[a])
            ax.set(title=title,xlabel="Adaptive round",ylabel="Cost of this operation (rho)",xlim=(0,34),ylim=(0,None))
            ax.xaxis.set_major_locator(MultipleLocator(5));finish_axes(ax)
            ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,-3),useMathText=True)
        axes[0].legend(loc="upper left",frameon=False)
        fig.supxlabel("Full Adult | rho = 0.01 | seed 9000 | one paired pilot\n"
                      "Trajectories overlap through round 24. Each arm ends at its own final affordable round.",
                      fontsize=9,color="#444444")
        export(fig,folder,"round_budgets",files)

        fig,ax=plt.subplots(figsize=(8,3.9),layout="constrained")
        fig.suptitle("Final accuracy: one paired Adult pilot",fontsize=15,fontweight="bold")
        for i,(row,color,marker) in enumerate(zip(accuracy,(BLUE,GREEN,ORANGE),("s","D","o"))):
            ax.scatter(row["error"],i,color=color,marker=marker,s=80,zorder=3)
            ax.text(row["error"]+.003,i,f"{row['error']:.5f}",va="center",fontsize=11)
        ax.set(yticks=range(3),yticklabels=[r["label"] for r in accuracy],xlabel="Mean normalized three-way L1 error (lower is better)",
               xlim=(0,.18),ylim=(2.6,-.6))
        finish_axes(ax);ax.grid(axis="x",color="#DEDEDE",linewidth=.7)
        fig.supxlabel("rho = 0.01 | seed 9000 | no per-round accuracy was logged\n"
                      "Extra-fitting control: 7,000 additional iterations, no new measurements. No confidence intervals (n = 1 pair).",
                      fontsize=9,color="#444444")
        export(fig,folder,"final_accuracy",files)
    for name in ("spending.csv","round_budgets.csv","final_accuracy.csv"): files[name]=common.sha(folder/name)
    description="""# Adult pilot figures

One paired seed (9000), rho=.01, full Adult. These are descriptive figures;
there are no confidence intervals or accuracy-versus-round observations.

- privacy_spending: summed release cost and maximum attribute exposure versus
  adaptive round. Round 0 is after all one-way warm measurements. Scalar ends
  at round25; attribute accounting ends at round32. Lines do not extend beyond
  observed endpoints. Summed cost is diagnostic in the attribute arm.
- round_budgets: actual measurement and SELECT costs in each adaptive round.
  These are operation costs, not an error curve or a common Gaussian stddev.
- final_accuracy: separate endpoint observations, unconnected across unordered
  methods. Extra-fitting scalar reuses its old noisy measurements.

CSV files contain every plotted numeric observation, with per-attribute
exposures also included in spending.csv. No smoothing, interpolation model,
seed averaging, exclusions or new private-data access was used. Colors are
supplemented by distinct markers and line styles. All figures are general
research drafts; no journal-specific compliance is claimed.

Reproduce from repository root:
`.venv/Scripts/python.exe -B -m experiment.diagnostics.adaptive_accounting_figures`
Use --force only to explicitly replace outputs. Plotting lives outside the
frozen study's source globs, so it does not invalidate its source fingerprint.
Scientific-visualization skill used (Kassis et al., Scientific Agent Skills,
2026, https://doi.org/10.48550/arXiv.2609.00065).
"""
    (folder/"README.md").write_text(description,encoding="utf-8",newline="\n")
    files["README.md"]=common.sha(folder/"README.md")
    images={}
    for name in stems:
        with Image.open(folder/f"{name}.png") as im:
            im.verify()
        with Image.open(folder/f"{name}.png") as im:
            images[name]=dict(pixels=list(im.size),dpi=list(im.info.get("dpi",[])),mode=im.mode)
    dump(folder/"manifest.json",dict(study_fingerprint=PIN,script_sha256=common.sha(Path(__file__)),
        inputs_sha256={str(p.relative_to(common.ROOT)):common.sha(p) for p in inputs.values()},
        outputs_sha256=files,images=images,python=platform.python_version(),matplotlib=matplotlib.__version__,
        replication="one paired seed; repeated rounds are not independent replicates",uncertainty="not estimated",
        transformations=["exact fraction ledger replay at warm-start and round endpoints",
                         "read actual per-round operation costs","read three final accuracy endpoints"],
        alt_text={"privacy_spending":"Two line plots. Scalar stops at round25 with summed cost .01 and maximum attribute exposure .00562. Attribute accounting reaches round32 with summed cost .02812 and maximum exposure .01.",
                  "round_budgets":"Two line plots of operation rho versus round. Both arms use identical costs through round24, then terminal allocations and stopping differ.",
                  "final_accuracy":"Three unconnected points: scalar error .14745, scalar with extra fitting .14732, attribute accounting .11639. One paired seed only."}))
    assert common.fingerprint()==PIN
    print(json.dumps(dict(output=str(folder),images=images,frozen_identity_preserved=True),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--force",action="store_true")
    main(p.parse_args().force)
