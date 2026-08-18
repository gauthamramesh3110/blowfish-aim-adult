"""Inference: Private-PGM (`mbi`) fitted to the noisy measurements.

Every measurement is a linear function of one marginal, so a set of them is one
over-determined system in one unknown -- the data distribution.  Private-PGM
minimises

    sum_r  || (Q_r M_r(model) - y_r) / scale_r ||^2

by mirror descent over the *marginal polytope*, representing the model as a
graphical model over the measured cliques rather than as a dense joint.  The
model class is the same log-linear family the old dense fit reached; what
changes is that the junction tree is built explicitly instead of the whole
joint being held in memory.

This module is the adapter, and it is deliberately thin.  Three things have to
be translated at the boundary:

  cliques     the rest of this codebase names marginals by axis index -- (0, 3)
              -- because `policy` and the scoring index into the schema.  mbi
              names them by attribute -- ("age", "workclass").  `clique`
              converts, and the *order* matters: mbi's `project` is
              order-sensitive, and policy.product_edges lays cells out in C
              order over S.

  marginals   `marginal` works on the true `Dataset` and on a fitted model
              alike, because mbi gives both the same `project` interface.  No
              caller ever holds the joint: that is what decouples the number of
              attributes from memory.

  the policy  mbi's LinearMeasurement carries a `query` -- any linear function
              of the marginal -- and its loss is ||query(mu) - y||^2/stddev^2.
              That is exactly the Blowfish transform's slot: `Transform` below
              is P_G^-1, so the residual is taken in edge space where the noise
              is isotropic, and mbi's autodiff supplies the adjoint that used
              to be written by hand as `Graph.back`.

  the total   mirror descent takes `known_total` rather than renormalising each
              iteration.  It must be passed explicitly here: mbi can infer it
              from the measurements, but only from *identity* ones, and in the
              policy arm every measurement lives on the edges instead.
"""
import os

import jax

# mbi stalls or diverges in float32; the counts here run to 32,561.
jax.config.update("jax_enable_x64", True)

# At fourteen attributes this module is compile-bound, not compute-bound.  The
# model is small -- a few hundred KB of potentials, junction-tree cliques in the
# tens of thousands of cells -- but SELECT projects 91 candidates per round and
# the scoring projects 364, and *the clique set changes every round*, so every
# one of those is a program XLA has never seen and will never see again.
# Measured cold, one run was 703s of which roughly 500s was compilation.
#
# Two settings turn that around.  Neither touches a number: a projection is the
# same variable elimination either way, and the sweep's workload error agrees to
# every digit printed.
#
#   persistent cache    compilation is keyed by shape, and the shapes recur
#                       across rounds, seeds and arms even when whole programs
#                       do not.  Paying once for the sweep instead of once per
#                       run is a 4-5x saving on its own.
#   eager projections   jit fuses a projection into a single program unique to
#                       (clique set, query shape), which the cache can never
#                       reuse.  Run loose, the same work decomposes into
#                       primitives the cache hits constantly.  `fit` keeps jit,
#                       because it runs one program a thousand times over --
#                       which is what jit is actually for.
#
# Together: 1758s -> 99s for one run and its scoring.
CACHE = os.environ.get("BLOWFISH_JAX_CACHE", ".jaxcache")
jax.config.update("jax_compilation_cache_dir", CACHE)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import jax.numpy as jnp                                     # noqa: E402
import numpy as np                                          # noqa: E402
from mbi import Dataset, Domain, Factor, LinearMeasurement, estimation  # noqa: E402

_DOMAINS = {}


def domain(sch):
    """mbi's Domain for a schema, built once and reused."""
    if sch not in _DOMAINS:
        _DOMAINS[sch] = Domain(sch.names, sch.sizes)
    return _DOMAINS[sch]


def clique(S, sch):
    """Axis-index tuple -> mbi's attribute-name tuple, order preserved."""
    return tuple(sch.attrs[i].name for i in S)


def dataset(recs, sch):
    """The true data as something marginals can be projected out of."""
    return Dataset(recs, domain(sch))


def marginal(p, S, sch):
    """Sum `p` down to the axes in S.

    `p` is anything mbi can project -- the true `Dataset` or a fitted model --
    which is why `select` and the scoring can treat the two alike.  Neither
    path forms the joint: a Dataset counts records into the clique's cells, and
    a model runs variable elimination over the junction tree.

    Run eagerly, for the reason given at the top of the module.  This is the
    read side; `fit` is the write side and stays jitted.
    """
    with jax.disable_jit():
        return np.asarray(p.project(clique(S, sch)).datavector()).reshape(
            [sch.attrs[i].size for i in S])


def total(p):
    """Record count of `p`.  The empty clique is the whole-table count."""
    return float(np.asarray(p.project(()).datavector())[0])


class Transform:
    """P_G^-1 as an mbi query: cell-space marginal -> edge weights.

    The same two steps as `policy.Graph.transform` -- levels, then differences
    along each edge -- written in `jnp` so mbi can trace and differentiate it.
    Differentiating it is the point: the gradient mbi derives is `(P_G^-1)^T r`,
    which is what `Graph.back` computed explicitly.

    `query` is a static field of mbi's measurement pytree, so it has to hash.
    It is hashed by identity and cached per graph, which also keeps mbi's jit
    cache warm across rounds.
    """

    def __init__(self, G):
        self.G = G
        self.packed = G.kron.pack(jnp)      # eigenvectors and the rank-2c term
        self.U = jnp.asarray(G.U)
        self.V = jnp.asarray(G.V)

    def __call__(self, f):
        z = jnp.concatenate([self.G.solve(f.datavector(), jnp, self.packed),
                             jnp.zeros(1)])
        return z[self.U] - z[self.V]

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other


_CACHE = {}


def transform(G):
    """The query for one policy graph, built once and reused.

    Keyed by the graph's own schema too: two schemas can name the same axis
    tuple and mean different things.
    """
    key = (G.sch, G.S, G.bounded)
    if key not in _CACHE:
        _CACHE[key] = Transform(G)
    return _CACHE[key]


def fit(meas, scales, n, iters, sch, graphs=None, potentials=None):
    """Fit a graphical model to the measurements so far.

    `scales[S]` already carries the policy sensitivity and the 1/sqrt(k) of
    repeated measurements, so it drops straight into `stddev` -- mbi divides by
    it exactly as the objective above says.

    A missing `graphs[S]` means a stock cell-space measurement, so both kinds
    mix in one fit.  `potentials` warm-starts from the previous round; mbi
    expands them over any newly measured clique itself.

    `n` is the *measured* record count, not the true one.
    """
    graphs = graphs or {}
    # `meas[S]` keeps the marginal's natural shape in the stock arm and is
    # already flat in edge space, so ravel covers both.
    ms = [LinearMeasurement(
              np.asarray(y).ravel(), clique(S, sch), stddev=float(scales[S]),
              query=transform(graphs[S]) if S in graphs else Factor.datavector)
          for S, y in meas.items()]
    return estimation.mirror_descent(domain(sch), ms, known_total=float(n),
                                     potentials=potentials, iters=iters)


if __name__ == "__main__":
    import itertools

    from mbi import Factor

    import policy
    from data import load
    from datasets import adult

    recs, sch = load(adult)
    true = dataset(recs, sch)
    rng = np.random.default_rng(0)

    # 1. Axis alignment.  mbi flattens a marginal in the same C order that
    # policy.product_edges assumes.  If it did not, the policy arm would be
    # silently wrong rather than broken, so check it directly: project a Factor
    # built from one marginal down to every sub-clique.
    bad = 0
    for S in sch.three_way():
        f = Factor(domain(sch).project(clique(S, sch)),
                   jnp.asarray(marginal(true, S, sch)))
        for r in (1, 2):
            for T in itertools.combinations(S, r):
                bad += np.abs(np.asarray(f.project(clique(T, sch)).datavector())
                              - marginal(true, T, sch).ravel()).max() > 1e-6
    print(f"axis alignment: {bad} mismatched sub-clique projections")
    assert bad == 0

    # 2. The query is P_G^-1, and mbi's autodiff of it is Graph.back -- the
    # adjoint the dense fit used to write out by hand.
    print(f"\n{'S':<9}{'relation':<11}{'k':>6}{'|q - transform|':>18}"
          f"{'|autodiff - back|':>20}")
    for S in [(0,), (3,), (4,), (2, 4), (0, 3), (3, 4)]:
        for bounded in (False, True):
            G = policy.graph(S, sch, bounded)
            q, x = transform(G), marginal(true, S, sch)
            f = Factor(domain(sch).project(clique(S, sch)), jnp.asarray(x))
            e_fwd = np.abs(np.asarray(q(f)) - G.transform(x)).max()

            y = G.transform(x) + rng.normal(0, 5.0, size=len(G.U))
            loss = lambda v: 0.5 * jnp.sum(                    # noqa: E731
                (q(Factor(f.domain, v)) - jnp.asarray(y)) ** 2)
            e_adj = np.abs(np.asarray(jax.grad(loss)(jnp.asarray(x))
                                      ).reshape(x.shape)
                           - G.back(G.transform(x) - y)).max()
            print(f"{str(S):<9}{'bounded' if bounded else 'unbounded':<11}"
                  f"{G.k:>6}{e_fwd:>18.2e}{e_adj:>20.2e}")
            assert e_fwd < 1e-9 and e_adj < 1e-9

    # 3. A fit honours the total it was given, stays non-negative, and is
    # projectable by exactly the same call as the true data.
    meas = {S: marginal(true, S, sch) for S in [(0,), (2,), (4,), (0, 2)]}
    m = fit(meas, dict.fromkeys(meas, 1.0), 32561.0, 100, sch)
    print(f"\nfit: total {total(m):.1f} (asked 32561.0), "
          f"true total {total(true):.1f}")
    assert abs(total(m) - 32561.0) < 1.0
    for S in [(0,), (1, 3), (0, 2, 4)]:
        assert marginal(m, S, sch).shape == marginal(true, S, sch).shape
        assert marginal(m, S, sch).min() >= 0
    print("model and data project alike on 1-, 2- and 3-way cliques")
