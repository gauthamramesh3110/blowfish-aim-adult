"""Small adapter between the experiment and Private-PGM (``mbi``).

``marginal`` asks either the real data or a fitted model for the same marginal.
``fit`` combines all noisy measurements into a graphical model without forming
the full joint distribution. ``Transform`` lets a Blowfish edge-space
measurement participate in the same fit as a standard count measurement.

The rest of this file handles axis-name conversion, JAX configuration, and the
known record total required by Private-PGM.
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
from jax.experimental.sparse import BCOO                    # noqa: E402
from mbi import Dataset, Domain, Factor, LinearMeasurement, estimation  # noqa: E402

_DOMAINS = {}


def domain(dom):
    """mbi's Domain for an encoded domain, built once and reused."""
    if dom not in _DOMAINS:
        _DOMAINS[dom] = Domain(dom.names, dom.sizes)
    return _DOMAINS[dom]


def clique(S, dom):
    """Axis-index tuple -> mbi's attribute-name tuple, order preserved."""
    return tuple(dom.names[axis] for axis in S)


def dataset(recs, dom):
    """The true data as something marginals can be projected out of."""
    return Dataset(recs, domain(dom))


def marginal(p, S, dom):
    """Sum `p` down to the axes in S.

    `p` is anything mbi can project -- the true `Dataset` or a fitted model --
    which is why `select` and the scoring can treat the two alike.  Neither
    path forms the joint: a Dataset counts records into the clique's cells, and
    a model runs variable elimination over the junction tree.

    Run eagerly, for the reason given at the top of the module.  This is the
    read side; `fit` is the write side and stays jitted.
    """
    with jax.disable_jit():
        return np.asarray(p.project(clique(S, dom)).datavector()).reshape(
            [dom.sizes[axis] for axis in S])


def total(p):
    """Record count of `p`.  The empty clique is the whole-table count."""
    return float(np.asarray(p.project(()).datavector())[0])


class Transform:
    """P_G^-1 as an mbi query: cell-space marginal -> edge weights.

    The same two steps as `policy.Graph.transform` -- solve for levels, then
    multiply by `P_G.T` -- written in JAX so mbi can trace and differentiate it.
    Differentiating it is the point: the gradient mbi derives is `(P_G^-1)^T r`,
    which is what `Graph.back` computed explicitly.

    `query` is a static field of mbi's measurement pytree, so it has to hash.
    It is hashed by identity and cached per graph, which also keeps mbi's jit
    cache warm across rounds.
    """

    def __init__(self, G):
        self.G = G
        self.inverse = jnp.asarray(G.solver.inverse)
        self.P_G_T = BCOO.from_scipy_sparse(G.P_G.T)

    def __call__(self, f):
        z = self.inverse @ f.datavector().reshape(-1)
        return self.P_G_T @ z

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other


_CACHE = {}


def transform(G):
    """The query for one policy graph, built once and reused.

    Graphs are already cached by their sizes, thresholds, axes, and relation.
    """
    if G not in _CACHE:
        _CACHE[G] = Transform(G)
    return _CACHE[G]


def fit(meas, scales, n, iters, dom, graphs=None, potentials=None):
    """Fit a graphical model to the measurements so far.

    `scales[S]` already carries the policy sensitivity and the 1/sqrt(k) of
    repeated measurements, so it drops straight into `stddev` -- mbi divides by
    it exactly as the objective above says.

    A missing `graphs[S]` means a standard cell-space measurement, so both kinds
    mix in one fit.  `potentials` warm-starts from the previous round; mbi
    expands them over any newly measured clique itself.

    `n` is the *measured* record count, not the true one.
    """
    graphs = graphs or {}
    # `meas[S]` keeps the marginal's natural shape in the standard arm and is
    # already flat in edge space, so ravel covers both.
    ms = [LinearMeasurement(
              np.asarray(y).ravel(), clique(S, dom), stddev=float(scales[S]),
              query=transform(graphs[S]) if S in graphs else Factor.datavector)
          for S, y in meas.items()]
    return estimation.mirror_descent(domain(dom), ms, known_total=float(n),
                                     potentials=potentials, iters=iters)


if __name__ == "__main__":
    import itertools

    from mbi import Factor

    import policy
    from data import encode
    from policy_comparison.adult import encoding, policy_spec

    recs, dom = encode(encoding)
    pol = policy.make_policy(dom, policy_spec.THRESHOLDS)
    true = dataset(recs, dom)
    rng = np.random.default_rng(0)

    # 1. Axis alignment.  mbi flattens a marginal in the same C order that
    # policy.product_incidence assumes.  If it did not, the policy arm would be
    # silently wrong rather than broken, so check it directly: project a Factor
    # built from one marginal down to every sub-clique.
    bad = 0
    for S in dom.three_way():
        f = Factor(domain(dom).project(clique(S, dom)),
                   jnp.asarray(marginal(true, S, dom)))
        for r in (1, 2):
            for T in itertools.combinations(S, r):
                bad += np.abs(np.asarray(f.project(clique(T, dom)).datavector())
                              - marginal(true, T, dom).ravel()).max() > 1e-6
    print(f"axis alignment: {bad} mismatched sub-clique projections")
    assert bad == 0

    # 2. The query is P_G^-1, and mbi's autodiff of it is Graph.back -- the
    # adjoint the dense fit used to write out by hand.
    print(f"\n{'S':<9}{'relation':<11}{'k':>6}{'|q - transform|':>18}"
          f"{'|autodiff - back|':>20}")
    age = dom.axis("age")
    workclass = dom.axis("workclass")
    income = dom.axis("income")
    education = dom.axis("education.num")
    cases = [(age,), (workclass,), (income,), (education, income),
             (age, workclass), (workclass, income)]
    for S in cases:
        for bounded in (False, True):
            G = policy.graph(S, dom, pol, bounded)
            q, x = transform(G), marginal(true, S, dom)
            f = Factor(domain(dom).project(clique(S, dom)), jnp.asarray(x))
            e_fwd = np.abs(np.asarray(q(f)) - G.transform(x)).max()

            y = G.transform(x) + rng.normal(0, 5.0, size=G.P_G.shape[1])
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
    meas_axes = [(age,), (education,), (income,), (age, education)]
    meas = {S: marginal(true, S, dom) for S in meas_axes}
    m = fit(meas, dict.fromkeys(meas, 1.0), 32561.0, 100, dom)
    print(f"\nfit: total {total(m):.1f} (asked 32561.0), "
          f"true total {total(true):.1f}")
    assert abs(total(m) - 32561.0) < 1.0
    for S in [(age,), (workclass, education), (age, education, income)]:
        assert marginal(m, S, dom).shape == marginal(true, S, dom).shape
        assert marginal(m, S, dom).min() >= 0
    print("model and data project alike on 1-, 2- and 3-way cliques")
