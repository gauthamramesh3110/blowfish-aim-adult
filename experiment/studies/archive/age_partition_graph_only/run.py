"""Original graph3/standard3 pipeline; only the public policy-graph factory changes."""
import argparse
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csc_array, hstack

from experiment.mechanism import aim, optimized_aim, pgm, policy, projection
from experiment.mechanism.data import Domain, encode
from experiment.studies.policy_comparison.adult import encoding as adult_encoding
from experiment.studies.policy_comparison.diabetes import encoding as diabetes_encoding
import jax

ROOT = Path('experiment/studies/archive/age_partition_graph_only')
GROUP_NAMES = ('infant', 'child', 'teenage', 'young_adult', 'middle_age', 'senior')
RANGES = ((0, 1), (2, 12), (13, 17), (18, 39), (40, 64), (65, None))
ARMS = ('standard_dp', 'partition_graph')
SETTINGS = dict(optimized=False, three_way=True, rounds=10, iters=1000,
                max_three_cells=256, max_model_mb=32, warm_share=.30, selection_share=.10)
SOURCES = ('experiment/mechanism/aim.py', 'experiment/mechanism/optimized_aim.py',
           'experiment/mechanism/pgm.py', 'experiment/mechanism/policy.py',
           'experiment/mechanism/projection.py', 'experiment/mechanism/model_guard.py',
           'experiment/mechanism/data.py',
           'experiment/studies/policy_comparison/adult/encoding.py',
           'experiment/studies/policy_comparison/diabetes/encoding.py')


def load(name):
    spec = adult_encoding if name == 'adult' else diabetes_encoding
    records, original = encode(spec)
    age = 'age' if name == 'adult' else 'Age'
    axis = original.names.index(age)
    if name == 'adult':
        # A bin cannot cross the approved 17/18 policy boundary. Identical in both arms.
        edges = np.asarray([15, 18, 20] + list(range(25, 100, 5)))
        raw = pd.read_csv(spec.CSV, usecols=['age']).age.to_numpy()
        records[:, axis] = np.searchsorted(edges, raw, side='right') - 1
        labels = np.searchsorted([2, 13, 18, 40, 65], edges[:-1], side='right')
        age_bins = [dict(lo=int(lo), hi=int(hi-1)) for lo, hi in zip(edges[:-1], edges[1:])]
        sizes, bins = list(original.sizes), list(original.bins)
        sizes[axis], bins[axis] = len(edges)-1, None
        domain = Domain(name, original.names, tuple(sizes), tuple(bins))
    else:
        labels = np.asarray([3]*4 + [4]*5 + [5]*4)
        bounds = [(18,24)] + [(lo,lo+4) for lo in range(25,80,5)] + [(80,None)]
        age_bins = [dict(lo=lo, hi=hi) for lo, hi in bounds]
        domain = original
    return pgm.dataset(records, domain), domain, age, labels, age_bins


class PartitionGraph(policy.PolicyGraph):
    """Existing incidence/right-inverse construction, grounded once per component.

    Anchors make the disconnected linear system invertible; they are not protected
    edges. ALL query coordinates (including anchors) receive the original Gaussian
    noise. No data-dependent totals or component constraints enter fitting.
    """
    def __init__(self, clique, shape, age_axis, groups):
        self.clique, self.shape, self.relation = clique, shape, 'bounded'
        self.cells = int(np.prod(shape))
        if self.cells > policy.MAX_CELLS:
            raise ValueError('original solver cell limit exceeded')
        full = policy.incidence(shape, (None,)*len(shape))
        starts = full.indptr[:-1]
        source, target = full.indices[starts], full.indices[starts+1]
        cell_groups = np.asarray(groups)[np.indices(shape)[age_axis].reshape(-1)]
        self.edges = csc_array(full[:, cell_groups[source] == cell_groups[target]])
        representatives = np.asarray([np.flatnonzero(cell_groups == g)[0]
                                      for g in np.unique(cell_groups)])
        anchors = csc_array((np.ones(len(representatives)),
                             (representatives, np.arange(len(representatives)))),
                            shape=(self.cells, len(representatives)))
        self.P_G = csc_array(hstack([self.edges, anchors], format='csc'))
        laplacian = (self.P_G @ self.P_G.T).toarray()
        self.inverse = np.linalg.inv(laplacian)
        self.penalty = float(np.sqrt(np.diag(laplacian)).sum())
        self.sensitivity = self._sensitivity(False)
        self.anchor_count = len(representatives)


@lru_cache(maxsize=None)
def partition_graph(clique, shape, age_axis, groups):
    if age_axis < 0:
        return policy.PolicyGraph(clique, shape, (None,)*len(shape), 'bounded')
    return PartitionGraph(clique, shape, age_axis, groups)


@contextmanager
def graph_factory(domain, age, groups):
    original = policy.graph
    def build(clique, supplied_domain, thresholds, relation):
        assert supplied_domain == domain and relation == 'bounded' and thresholds == {}
        clique = tuple(clique)
        axis = clique.index(age) if age in clique else -1
        return partition_graph(clique, domain.shape(clique), axis, tuple(groups))
    policy.graph = build
    try:
        yield
    finally:
        policy.graph = original


def evaluate(true, model, domain, age, labels):
    # Ground truth group sums are calculated ONLY after the mechanism returns.
    projector = projection.Projector(model, domain)
    actual, estimated = true.marginal((age,)).ravel(), projector((age,)).ravel()
    real_groups = np.bincount(labels, weights=actual, minlength=6)
    fitted_groups = np.bincount(labels, weights=estimated, minlength=6)
    occupied = np.unique(labels)
    tables = [dict(clique=list(cl), age_included=age in cl,
                   l1=float(np.abs(true.marginal(cl)-projector(cl)).sum()/true.total))
              for cl in domain.three_way()]
    return dict(partition_mae_records=float(np.abs(fitted_groups-real_groups)[occupied].mean()),
                partition_l1=float(np.abs(fitted_groups-real_groups).sum()/true.total),
                partition_counts=[dict(group=name, true=float(x), estimated=float(y),
                                       absolute_error=float(abs(x-y)), domain_present=i in occupied)
                    for i,(name,x,y) in enumerate(zip(GROUP_NAMES, real_groups, fitted_groups))],
                age_histogram_mae_records=float(np.abs(estimated-actual).mean()),
                age_histogram_l1=float(np.abs(estimated-actual).sum()/true.total),
                age_histogram_true=actual.tolist(), age_histogram_estimated=estimated.tolist(),
                three_way_age_l1=float(np.mean([r['l1'] for r in tables if r['age_included']])),
                three_way_all_l1=float(np.mean([r['l1'] for r in tables])), three_way_tables=tables)


def checks():
    # Connected specialization must be exactly the old graph construction.
    graph = PartitionGraph(('age','category'), (5,3), 0, (0,0,0,0,0))
    original = policy.PolicyGraph(('age','category'), (5,3), (None,None), 'bounded')
    np.testing.assert_array_equal(graph.P_G.toarray(), original.P_G.toarray())
    np.testing.assert_allclose(graph.inverse, original.inverse, atol=1e-12)
    # Disconnected case: complete reconstruction, including noisy component directions.
    graph = PartitionGraph(('age','category'), (5,3), 0, (0,0,1,1,1))
    assert graph.anchor_count == 2
    Q = graph.P_G.T @ graph.inverse
    np.testing.assert_allclose(graph.P_G @ Q, np.eye(15), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(Q @ graph.edges.toarray(), axis=0).max(),
                               graph.sensitivity, atol=1e-12)
    changes = Q @ graph.edges.toarray()
    np.testing.assert_allclose(changes[-2:], 0, atol=1e-12)
    x = np.arange(1,16,dtype=float).reshape(5,3)
    totals = np.array([x[:2].sum(), x[2:].sum()])
    np.testing.assert_allclose(graph.transform(x)[-2:], totals, atol=1e-10)
    noisy = aim.noisy(x, 2., np.random.default_rng(91), graph, 'bounded')
    assert np.all(np.abs(noisy[-2:]-totals) > 1e-5)
    query = pgm.policy_query(graph)
    from mbi import Factor
    factor = Factor(pgm.mbi_domain(Domain('toy', ('age','category'), (5,3))), x)
    np.testing.assert_allclose(np.asarray(query(factor)), graph.transform(x), atol=1e-10)
    # Ordinary, unmodified fitting uses only noisy observations and public N.
    states = {('age','category'): aim.Measurement(noisy, 2*graph.sensitivity, graph)}
    model = pgm.fit(states, float(x.sum()), 1000, Domain('toy', ('age','category'), (5,3)))
    fitted = projection.Projector(model, Domain('toy', ('age','category'), (5,3)))(('age',)).ravel()
    inferred = np.array([fitted[:2].sum(), fitted[2:].sum()])
    assert np.max(np.abs(inferred-totals)) > .01
    print('PASS original-connected parity, disconnected reconstruction, exact sensitivity, noisy anchors, JAX query, ordinary unconstrained fitting', flush=True)
    print('TOY true totals', totals, 'fitted totals', inferred, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('adult','diabetes'))
    parser.add_argument('--rhos', type=float, nargs='+', default=[.0025,.01,.04])
    parser.add_argument('--seeds', type=int, nargs='+', default=[10,11,12,13,14])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        checks(); return
    true, domain, age, labels, age_bins = load(args.dataset)
    source_paths = SOURCES + (str(ROOT/'run.py'), str(ROOT/'PROTOCOL.md'))
    fingerprints = {p:digest(p) for p in source_paths}
    path = ROOT/'results'/(args.dataset+'.json')
    document = dict(study='age_partition_graph_only', dataset=args.dataset, rows=int(true.total),
        domain=dict(zip(domain.names,domain.sizes)), age_bins=age_bins, age_bin_groups=labels.tolist(),
        ranges={n:list(b) for n,b in zip(GROUP_NAMES,RANGES)},
        policy='bounded; complete age edges within each group, no cross-group age edges; other attributes full coordinate graphs',
        mechanism='unchanged optimized_aim.run(optimized=False, three_way=True); original pgm.fit; graph factory substitution only',
        fitting_information='no exact group counts or group constraints; only public N and noisy observations',
        graph_extension='original P_G.T inverse(P_G P_G.T), one noisy anchor per connected component',
        rhos=args.rhos, seeds=args.seeds, arms=list(ARMS), settings=SETTINGS,
        source_sha256=fingerprints, dataset_sha256=digest(Path('dataset')/(args.dataset+'.csv')),
        environment=dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__,
                         pandas=pd.__version__, platform=platform.platform()),
        sampling='none; fitted-model errors', runs=[])
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert {k:v for k,v in old.items() if k!='runs'} == {k:v for k,v in document.items() if k!='runs'}, 'resume metadata mismatch'
        document=old
    else:
        save(path, document)
        with zipfile.ZipFile(path.with_suffix('.source.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for source in source_paths:
                archive.write(source,source)
    complete={(r['rho'],r['seed'],r['arm']) for r in document['runs']}
    order=np.random.default_rng(20261014)
    for rho in args.rhos:
        for seed in args.seeds:
            block=list(ARMS); order.shuffle(block)
            for arm in block:
                if (rho,seed,arm) in complete:
                    continue
                print('START',args.dataset,rho,seed,arm,flush=True)
                started=time.perf_counter()
                if arm=='partition_graph':
                    with graph_factory(domain,age,labels):
                        model, selected, diagnostics=optimized_aim.run(true,domain,{},rho,seed,
                            relation='bounded',measurement='policy',**SETTINGS)
                else:
                    model, selected, diagnostics=optimized_aim.run(true,domain,{},rho,seed,
                        relation='bounded',measurement='standard',**SETTINGS)
                outcome=evaluate(true,model,domain,age,labels)
                document['runs'].append(dict(rho=rho,seed=seed,arm=arm,**outcome,
                    seconds=time.perf_counter()-started, selected=[list(cl) for cl in selected],
                    diagnostics=diagnostics))
                save(path,document)
                print('DONE',args.dataset,rho,seed,arm,'groupMAE',outcome['partition_mae_records'],
                      'ageMAE',outcome['age_histogram_mae_records'],'age3',outcome['three_way_age_l1'],
                      'seconds',time.perf_counter()-started,flush=True)
                del model
                jax.clear_caches()
    assert fingerprints=={p:digest(p) for p in source_paths},'source changed during execution'
    print('COMPLETE',path,flush=True)


if __name__=='__main__':
    main()
