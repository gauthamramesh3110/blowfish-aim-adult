"""NumPy-only analytic/simulation check; NOT an AIM or PGM result."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment.mechanism.data import encode
from experiment.mechanism import policy
from experiment.studies.policy_comparison.adult import encoding as adult_encoding
from experiment.studies.policy_comparison.diabetes import encoding as diabetes_encoding

ROOT = Path("experiment/studies/archive/age_partition")
NAMES = ("infant", "child", "teenage", "young_adult", "middle_age", "senior")
ARMS = ("standard_dp", "full_graph", "partition_direct", "partition_graph")


def edge_resistance(shape, axis):
    """Exact Cartesian complete-graph effective resistance of an axis edge."""
    others = [i for i in range(len(shape)) if i != axis]
    terms = []
    for mask in itertools.product((0, 1), repeat=len(others)):
        weight, eigenvalue = 1., float(shape[axis])
        for index, positive in zip(others, mask):
            size = shape[index]
            weight *= (1 - 1 / size) if positive else (1 / size)
            if positive:
                eigenvalue += size
        terms.append(weight / eigenvalue)
    return 2 * sum(terms)


def checks():
    for shape in ((5,), (5,3), (1,2), (3,2,4)):
        E = policy.incidence(shape, (None,) * len(shape))
        L = (E @ E.T).toarray()
        Z = np.linalg.pinv(L, hermitian=True)
        cell = np.arange(int(np.prod(shape))).reshape(shape)
        for axis, size in enumerate(shape):
            if size < 2:
                continue
            src = np.take(cell, 0, axis=axis).ravel()
            dst = np.take(cell, 1, axis=axis).ravel()
            values = Z[src,src] + Z[dst,dst] - 2 * Z[src,dst]
            np.testing.assert_allclose(values, edge_resistance(shape, axis), rtol=1e-10, atol=1e-12)
    # Disconnected graph group totals are in the nullspace, including a singleton.
    shape, labels = (5,3), np.array([0,0,1,1,2])
    grid = np.arange(15).reshape(shape)
    src, dst = [], []
    for i in range(5):
        for j in range(i+1,5):
            if labels[i] == labels[j]:
                src.extend(grid[i]); dst.extend(grid[j])
    for i in range(3):
        for j in range(i+1,3):
            src.extend(grid[:,i]); dst.extend(grid[:,j])
    src, dst = np.asarray(src), np.asarray(dst)
    E = np.zeros((15,len(src))); E[src,np.arange(len(src))]=1; E[dst,np.arange(len(src))]=-1
    for group in range(3):
        indicator = np.repeat(labels == group, 3).astype(float)
        np.testing.assert_array_equal(indicator @ E, 0)
    L = E @ E.T
    Z = np.linalg.pinv(L, hermitian=True)
    actual = (Z[src,src] + Z[dst,dst] - 2*Z[src,dst]).max()
    expected = max(edge_resistance((int((labels==g).sum()),3),a)
                   for g in range(3) for a,s in enumerate((int((labels==g).sum()),3)) if s>1)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)
    print("PASS analytic resistance vs explicit graph; exact component invariants", flush=True)


def data(name):
    spec = adult_encoding if name == "adult" else diabetes_encoding
    records, domain = encode(spec)
    age = "age" if name=="adult" else "Age"
    axis = domain.names.index(age)
    sizes = list(domain.sizes)
    if name == "adult":
        edges = np.array([15,18,20] + list(range(25,100,5)))
        raw = pd.read_csv(spec.CSV, usecols=["age"]).age.to_numpy()
        code = np.searchsorted(edges,raw,side="right")-1
        labels = np.searchsorted([2,13,18,40,65],edges[:-1],side="right")
        sizes[axis] = len(labels)
    else:
        code = records[:,axis]
        labels = np.array([3]*4+[4]*5+[5]*4)
    hist = np.bincount(code,minlength=len(labels))
    group_sizes = np.bincount(labels,minlength=6)
    truth = np.bincount(labels,weights=hist,minlength=6)
    return domain.names, sizes, axis, labels, hist, group_sizes, truth, len(records)


def variances(shape, age_axis, group_sizes, arm, rho):
    """Per-cell variance per component for ONE hypothetical marginal release."""
    n = int(np.prod(shape))
    if arm in ("standard_dp","full_graph"):
        if arm == "standard_dp":
            variance = (1 - 1/n)/rho
        else:
            resistance = max(edge_resistance(shape,a) for a,s in enumerate(shape) if s>1)
            variance = resistance * sum(s-1 for s in shape)/(2*rho)
        return [(n,variance)]
    blocks = []
    for group_size in group_sizes:
        if not group_size:
            continue
        component = list(shape); component[age_axis] = int(group_size)
        blocks.append(tuple(component))
    if arm=="partition_direct":
        return [(int(np.prod(block)), (1-1/int(np.prod(block)))/rho) for block in blocks]
    resistance = max((edge_resistance(block,a) for block in blocks
                      for a,s in enumerate(block) if s>1),default=0.)
    return [(int(np.prod(block)),resistance*sum(s-1 for s in block)/(2*rho)) for block in blocks]


def main():
    checks()
    rho = .04
    rows, groups, all_tables = [], [], []
    details = {}
    for name in ("adult","diabetes"):
        names,sizes,axis,labels,hist,group_sizes,truth,N = data(name)
        present = group_sizes>0
        rho_warm = .30*rho/len(names)
        rho_measure = .60*rho/10
        expected_dp_groups = np.sqrt(2/np.pi) * np.sqrt(group_sizes*(1-group_sizes/len(hist))/rho_warm)
        for arm in ARMS:
            histogram_blocks = variances((len(hist),),0,group_sizes,arm,rho_warm)
            age_error = np.sqrt(2/np.pi)*sum(c*np.sqrt(v) for c,v in histogram_blocks)
            group_error = float(expected_dp_groups[present].mean()) if arm in ("standard_dp","full_graph") else 0.
            table_errors = []
            for clique in itertools.combinations(range(len(names)),3):
                if axis not in clique:
                    continue
                shape = tuple(sizes[a] for a in clique)
                blocks = variances(shape,clique.index(axis),group_sizes,arm,rho_measure)
                expected_l1 = float(np.sqrt(2/np.pi)*sum(c*np.sqrt(v) for c,v in blocks)/N)
                table_errors.append(expected_l1)
                all_tables.append(dict(dataset=name,arm=arm,clique="|".join(names[a] for a in clique),
                    cells=int(np.prod(shape)),expected_normalized_l1=expected_l1,
                    independent_hypothetical_release_rho=rho_measure))
            rows.append(dict(dataset=name,arm=arm,
                expected_partition_mae_records=group_error,
                expected_age_histogram_mae_records=age_error/len(hist),
                expected_age_histogram_l1=age_error/N,
                expected_age_threeway_l1=float(np.mean(table_errors)),
                age_threeway_tables=len(table_errors)))
            for i in range(6):
                groups.append(dict(dataset=name,arm=arm,group=NAMES[i],true_count=float(truth[i]),
                    domain_present=bool(present[i]),
                    expected_absolute_error_records=float(expected_dp_groups[i]) if arm in ("standard_dp","full_graph") else 0.))
        # Noise-only empirical sanity check of direct histogram projection.
        # No clipping/nonnegativity or synthetic generator is applied.
        rng = np.random.default_rng(20261014)
        z = rng.normal(size=(20000,len(hist)))/np.sqrt(rho_warm)
        dp_noise = z-z.mean(axis=1,keepdims=True)
        part_noise = z.copy()
        for group in np.flatnonzero(present):
            ids = labels==group
            part_noise[:,ids] -= part_noise[:,ids].mean(axis=1,keepdims=True)
        predicted = np.sqrt(2/np.pi)*np.sqrt((1-1/len(hist))/rho_warm)
        actual = np.abs(dp_noise).mean()
        assert abs(actual/predicted-1)<.02
        partition_errors = np.stack([part_noise[:,labels==g].sum(axis=1) for g in np.flatnonzero(present)],axis=1)
        assert np.abs(partition_errors).max()<1e-9
        details[name] = dict(rows=N,fine_age_cells=len(hist),group_sizes=group_sizes.tolist(),
            true_group_counts=truth.tolist(),rho_warm_age=rho_warm,rho_round_measure=rho_measure,
            noise_draws=20000,dp_age_mae_simulated=float(actual),dp_age_mae_analytic=float(predicted),
            partition_direct_mae_simulated=float(np.abs(part_noise).mean()),
            maximum_partition_total_noise=float(np.abs(partition_errors).max()),
            original_csv_sha256=hashlib.sha256(Path("dataset",name+".csv").read_bytes()).hexdigest())
    out=ROOT/"measurement_checks"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
    pd.DataFrame(groups).to_csv(out/"partition_counts.csv",index=False)
    pd.DataFrame(all_tables).to_csv(out/"age_threeway_tables.csv",index=False)
    pd.DataFrame(rows).to_json(out/"summary.json",orient="records",indent=2)
    (out/"checks.json").write_text(json.dumps({
        "scope":"Analytic Gaussian measurement errors, NOT fitted PGM/AIM errors.",
        "privacy_accounting":"Each three-way entry is a separate hypothetical release at the same round budget. "
            "Their mean is a diagnostic; jointly releasing all these tables would require additional composition.",
        "estimand":"Expected absolute errors of unbiased, unconstrained Gaussian counts, before clipping or fitting.",
        "constant_totals":"Standard DP/full graph know only N; partition arms know component totals.",
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "datasets":details},indent=2)+"\n")
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    main()
