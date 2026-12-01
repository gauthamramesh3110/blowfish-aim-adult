"""Summarize completed age-partition fitted-model runs; no JAX imports."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("experiment/studies/archive/age_partition")
ARMS = ("standard_dp", "full_graph", "partition_graph")
LABELS = {"standard_dp":"Standard DP", "full_graph":"Full graph control", "partition_graph":"Age partition"}
COLORS = {"standard_dp":"#E69F00", "full_graph":"#666666", "partition_graph":"#009E73"}
METRICS = ("partition_mae_records", "age_histogram_mae_records", "three_way_age_l1", "three_way_all_l1")


def ci(values, level=.95):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean())
    half=float(t.ppf((1+level)/2,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return mean,mean-half,mean+half


def main():
    rows, docs, hashes = [], {}, {}
    for dataset in ("adult","diabetes"):
        path=ROOT/"results"/(dataset+".json")
        doc=json.loads(path.read_text())
        docs[dataset]=doc
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        expected={(seed,arm) for seed in doc["seeds"] for arm in ARMS}
        actual={(r["seed"],r["arm"]) for r in doc["runs"]}
        assert actual==expected and len(doc["runs"])==len(expected), "Incomplete or duplicated run grid"
        assert doc["settings"]==docs["adult"]["settings"]
        assert doc["rho"]==.04 and doc["seeds"]==[20,21,22]
        assert doc["source_sha256"]==hashlib.sha256((ROOT/"run.py").read_bytes()).hexdigest()
        for source,digest in doc["dependency_sha256"].items():
            assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest
        for r in doc["runs"]:
            if r["arm"]=="partition_graph":
                assert r["partition_mae_records"]<1e-5
                for group in r["partition_counts"]:
                    assert group["absolute_error"]<1e-5
            assert len(r["history"])==10
            rows.append({"dataset":dataset, "seed":r["seed"], "arm":r["arm"], "rho":r["rho"],
                         "seconds":r["seconds"], **{m:r[m] for m in METRICS}})
    frame=pd.DataFrame(rows)
    out=ROOT/"analysis"; out.mkdir(exist_ok=True)
    frame.to_csv(out/"run_metrics.csv",index=False)
    summaries=[]
    for (dataset,arm),g in frame.groupby(["dataset","arm"]):
        for metric in METRICS:
            mean,lo,hi=ci(g[metric])
            summaries.append(dict(dataset=dataset,arm=arm,metric=metric,n=len(g),
                                   mean=mean,ci95_low=lo,ci95_high=hi))
    summary=pd.DataFrame(summaries); summary.to_csv(out/"summary.csv",index=False)
    paired=[]
    for dataset,g in frame.groupby("dataset"):
        part=g[g.arm=="partition_graph"].set_index("seed")
        for reference in ("standard_dp","full_graph"):
            base=g[g.arm==reference].set_index("seed")
            assert part.index.equals(base.index)
            for metric in METRICS:
                difference=part[metric]-base[metric]
                relative=difference/base[metric]
                mean,lo,hi=ci(difference)
                rm,rlo,rhi=ci(relative*100)
                paired.append(dict(dataset=dataset,reference=reference,metric=metric,n=3,
                    mean_paired_difference=mean,ci95_low=lo,ci95_high=hi,
                    ratio_of_means=part[metric].mean()/base[metric].mean(),
                    mean_paired_percent_change=rm,percent_ci95_low=rlo,percent_ci95_high=rhi))
    paired=pd.DataFrame(paired); paired.to_csv(out/"paired_contrasts.csv",index=False)

    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(2,3,figsize=(13.5,7),layout="constrained")
    plots=(("partition_mae_records","Partition-count MAE","Records"),
           ("age_histogram_mae_records","Fine age-histogram MAE","Records"),
           ("three_way_age_l1","Age-containing three-way error","Mean normalized L1"))
    for row,dataset in enumerate(("adult","diabetes")):
        for col,(metric,title,ylabel) in enumerate(plots):
            ax=axes[row,col]
            for x,arm in enumerate(ARMS):
                values=frame[(frame.dataset==dataset)&(frame.arm==arm)].sort_values("seed")[metric].to_numpy()
                ax.scatter(x+np.linspace(-.075,.075,len(values)),values,color=COLORS[arm],s=38,alpha=.7)
                ax.scatter(x,values.mean(),color=COLORS[arm],marker="_",s=300,linewidths=2.5)
            ax.set_xticks(range(3),[LABELS[a] for a in ARMS],rotation=15,ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(dataset.title()+" — "+title)
            ax.grid(axis="y",alpha=.25)
            maximum=float(frame[frame.dataset==dataset][metric].max())
            ax.set_ylim(bottom=-.025*maximum if metric=="partition_mae_records" else 0, top=1.12*maximum)
    fig.suptitle("Age partition policy: fitted-model errors at rho = 0.04\n"
                 "Dots: paired seeds 20–22; horizontal marks: means. No synthetic sampling.",fontsize=13)
    figure_paths=[]
    for extension in ("png","svg","pdf"):
        path=out/("age-partition-errors."+extension)
        fig.savefig(path,dpi=300,facecolor="white")
        figure_paths.append(path)
    plt.close(fig)
    public_group_rows=[]
    for dataset,doc in docs.items():
        for run in doc["runs"]:
            for item in run["partition_counts"]:
                public_group_rows.append(dict(dataset=dataset,seed=run["seed"],arm=run["arm"],**item))
    partition_frame=pd.DataFrame(public_group_rows)
    partition_frame.to_csv(out/"partition_counts.csv",index=False)
    partition_summary=partition_frame.groupby(["dataset","group","arm","true","domain_present"],as_index=False).absolute_error.mean()
    partition_summary.to_csv(out/"partition_summary.csv",index=False)
    age_rows=[]
    for dataset,doc in docs.items():
        for run in doc["runs"]:
            for bounds,actual,estimated in zip(doc["age_bins"],run["age_histogram_true"],run["age_histogram_estimated"]):
                age_rows.append(dict(dataset=dataset,seed=run["seed"],arm=run["arm"],**bounds,
                    true=actual,estimated=estimated,absolute_error=abs(actual-estimated)))
    pd.DataFrame(age_rows).to_csv(out/"age_bin_errors.csv",index=False)
    table=[]
    for dataset in ("adult","diabetes"):
        g=frame[frame.dataset==dataset].groupby("arm")[list(METRICS)].mean()
        for arm in ARMS:
            table.append("| "+dataset.title()+" | "+LABELS[arm]+" | "+
                f"{g.loc[arm,'partition_mae_records']:.4g} | {g.loc[arm,'age_histogram_mae_records']:.4f} | "+
                f"{g.loc[arm,'three_way_age_l1']:.6f} | {g.loc[arm,'three_way_all_l1']:.6f} |")
    notes=[]
    for dataset in ("adult","diabetes"):
        p=paired[(paired.dataset==dataset)&(paired.reference=="standard_dp")&(paired.metric=="three_way_age_l1")].iloc[0]
        h=paired[(paired.dataset==dataset)&(paired.reference=="standard_dp")&(paired.metric=="age_histogram_mae_records")].iloc[0]
        notes.append(f"- {dataset.title()}: partition/DP age-three-way ratio of means {p.ratio_of_means:.6f}; "
            f"mean paired change {p.mean_paired_percent_change:+.3f}%, descriptive 95% interval "
            f"[{p.percent_ci95_low:+.3f}%, {p.percent_ci95_high:+.3f}%]. "
            f"Fine-age ratio of means {h.ratio_of_means:.6f}.")
    report="""# Age partition experiment: completed fitted-model results

The Windows Security exclusion enabled JAX. The graph calibration, disconnected-subspace reconstruction, exact group invariants and constrained-PGM toy checks passed after fixing the keyword-only model constructor. All 18 full-dataset fitted-model runs completed: two datasets, three arms, three paired seeds. This report supersedes the earlier runtime-blocked status; the NumPy measurement calculations remain separate diagnostics.

Approved groups: infant 0–1, child 2–12, teenage 13–17, young adult 18–39, middle age 40–64, senior 65+. Other attributes retain full single-coordinate substitution protection. Cross-group age substitution is not protected. Bounded privacy only, public N. Age group totals are invariant and permitted to be exact in the partition arm.

Adult has ages 17–90; its original 15–19 histogram bin is split at 18 in ALL arms. Diabetes retains its 13 age codes: young-adult codes 1–4, middle-age 5–9, senior 10–13. Empty infant/child groups, and Diabetes's empty teenage group, are displayed in raw outputs but excluded from mean partition-count error.

## Observed fitted-model errors

Lower is better. These are means across three algorithm seeds, not expected measurement-noise calculations.

| Dataset | Arm | Partition MAE (records) | Fine-age MAE (records) | Age-three-way normalized L1 | All-three-way normalized L1 |
|---|---|---:|---:|---:|---:|
"""+ "\n".join(table)+"""

## Paired comparisons with standard DP

"""+ "\n".join(notes)+"""

Exact group totals are enforced INSIDE generation using the constrained marginal oracle at every fit. Evaluation does not overwrite fitted counts. Returned model potentials and marginals agree; group errors are numerical roundoff. This is an intentional disclosure permitted by the disconnected policy, not an improvement in privacy.

The three-way age comparison uses all three-way marginals containing age (Adult: 78, Diabetes: 210). The all-three-way metric is reported separately. Full graph is the same graph measurement family with all age substitutions connected, to distinguish policy effects from changes in measurement representation. Full graph's complete single-coordinate policy is not relabeled as arbitrary-record-substitution standard DP.

The figures show all seed observations and mean marks; descriptive 95% t intervals and paired differences are in CSV files. Three seeds at one budget do not establish formal equivalence, non-inferiority across budgets, or population generalization. A confidence interval containing zero is not proof that methods match. The +/-10% interpretive reference in the protocol was not used as an equivalence test.

This is the repository's fixed-round select–measure–fit pipeline, not a complete upstream AIM benchmark. All arms share two-way plus eligible three-way candidates (<=256 cells), 32 MiB model cap, 10 rounds, 1000 iterations per fit and 5000 final iterations, rho=.04 with 30/10/60 allocation. The selector uses the same raw-L1 sensitivity 2 and expected-noise penalty. There is no covariance search. Query selections may differ adaptively.

No sampled synthetic CSV is scored: errors are calculated from the fitted distributions. Sampling would add error unless group counts were preserved through stratified generation.

## Artifacts

- [Figure](analysis/age-partition-errors.png), [PDF](analysis/age-partition-errors.pdf), [SVG](analysis/age-partition-errors.svg).
- [Run metrics](analysis/run_metrics.csv), [summary and descriptive intervals](analysis/summary.csv), [paired contrasts](analysis/paired_contrasts.csv), [all partition counts](analysis/partition_counts.csv).
- Raw runs: results/adult.json and results/diabetes.json. Each records data/source fingerprints and runtime versions.
- [Protocol](PROTOCOL.md), [runner](run.py), [measurement-only diagnostic](measurement_check.py).

Run reproduction commands from the repository root with separate JAX caches; existing result documents are resumed only when settings and fingerprints match. Original experiments and figures are unchanged.
"""
    report += "\n## Error for each occupied age partition\n\nMean absolute errors in records over the three seeds. Partition-arm values below 1e-8 are displayed as zero.\n\n| Dataset | Group | True count | DP MAE | Full-graph MAE | Partition MAE |\n|---|---|---:|---:|---:|---:|\n"
    group_table=partition_summary[partition_summary.domain_present].pivot(index=["dataset","group","true"],columns="arm",values="absolute_error")
    for (dataset,group,actual),values in group_table.iterrows():
        partition_display="0" if values["partition_graph"]<1e-8 else f"{values['partition_graph']:.3g}"
        report += f"| {dataset.title()} | {group.replace('_',' ')} | {actual:.0f} | {values['standard_dp']:.4f} | {values['full_graph']:.4f} | {partition_display} |\n"
    report += "\n## Software and procedural guidance\n\nThe implementation uses the existing NumPy/SciPy/JAX/Private-PGM environment; exact versions and source fingerprints are recorded in the raw result documents. Experimental-design, statistical-analysis, and scientific-visualization procedural guidance came from Scientific Agent Skills.\n\nKassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065). This credits workflow guidance, not the Blowfish method or validation of these results.\n"
    (ROOT/"RESULT.md").write_text(report,encoding="utf-8")
    manifest={"run_source_sha256":hashes,"source_verified":True,"complete_runs":len(frame),
              "uncertainty":"descriptive paired 95% Student t intervals across 3 algorithm seeds",
              "figure_caption":"Two rows (Adult, Diabetes), three error metrics. Dots are seeds; horizontal marks are means.",
              "figure_formats":["png","svg","pdf"],"dpi":300,
              "scope":"Fitted PGM distributions, no synthetic sampling; isolated age-only partition policy.",
              "plot_sha256":{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in figure_paths},
              "analysis_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(frame.groupby(["dataset","arm"])[list(METRICS)].mean().to_string())
    print(paired[paired.reference=="standard_dp"].to_string(index=False))

if __name__=="__main__":
    main()
