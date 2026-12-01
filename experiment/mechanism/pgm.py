"""The small integration boundary between AIM and Private-PGM (``mbi``)."""
from functools import cache
import os

import jax

# Projection stays eager while mirror descent stays jitted. See ARCHITECTURE.md.
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_compilation_cache_dir",
                  os.environ.get("BLOWFISH_JAX_CACHE", ".jaxcache"))
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import jax.numpy as jnp                                     # noqa: E402
import numpy as np                                          # noqa: E402
from jax.experimental.sparse import BCOO                    # noqa: E402
from mbi import (Dataset as MbiDataset, Domain as MbiDomain, Factor,  # noqa: E402
                 LinearMeasurement, estimation)


@cache
def mbi_domain(domain):
    return MbiDomain(domain.names, domain.sizes)


class Data:
    """True records with explicitly cached exact marginals."""

    def __init__(self, records, domain):
        self.source = MbiDataset(records, mbi_domain(domain))
        self.domain = domain
        self._marginals = {}
        self.total = float(np.asarray(self.source.project(()).datavector())[0])

    def marginal(self, clique):
        clique = tuple(clique)
        if clique not in self._marginals:
            self._marginals[clique] = project(self.source, clique, self.domain)
        return self._marginals[clique]


def dataset(records, domain):
    return Data(records, domain)


def project(source, clique, domain):
    """Project either true data or a fitted model without forming the joint."""
    if isinstance(source, Data):
        return source.marginal(clique)
    with jax.disable_jit():
        values = source.project(tuple(clique)).datavector()
    return np.asarray(values).reshape(domain.shape(clique))


def total(source):
    return source.total if isinstance(source, Data) else float(source.total)


class PolicyQuery:
    """The policy query ``P_G.T @ inv(P_G P_G.T)`` in JAX."""

    def __init__(self, graph):
        self.inverse = jnp.asarray(graph.inverse)
        self.P_G_T = BCOO.from_scipy_sparse(graph.P_G.T)

    def __call__(self, factor):
        levels = self.inverse @ factor.datavector().reshape(-1)
        return self.P_G_T @ levels

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other


class MatrixQuery:
    """A public dense strategy operator; autodiff supplies its exact adjoint."""

    def __init__(self, graph):
        self.matrix = jnp.asarray(graph.matrix)

    def __call__(self, factor):
        return self.matrix @ factor.datavector().reshape(-1)

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other


@cache
def policy_query(graph):
    return MatrixQuery(graph) if hasattr(graph, 'matrix') else PolicyQuery(graph)


def fit(measurements, n, iters, domain, potentials=None):
    """Fit all current measurements and return a projectable PGM model."""
    return fit_scoped(measurements.items(), n, iters, domain, potentials=potentials)


def fit_scoped(measurements, n, iters, domain, potentials=None):
    """Fit scoped measurements, including distinct operators on the same scope."""
    private = [
        LinearMeasurement(
            state.values.ravel(), clique, stddev=float(state.stddev),
            query=(Factor.datavector if state.graph is None
                   else policy_query(state.graph)))
        for clique, state in measurements
    ]
    return estimation.mirror_descent(
        mbi_domain(domain), private, known_total=float(n),
        potentials=potentials, iters=iters)
