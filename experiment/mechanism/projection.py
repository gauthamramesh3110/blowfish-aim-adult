"""Exact NumPy variable elimination for repeated queries of a released model.

This is an execution optimization, not an approximation or a new estimator.
The original eager JAX projection remains available as the validation reference.
"""
import numpy as np
from scipy.special import logsumexp


class Projector:
    def __init__(self, model, domain):
        self.domain = domain
        self.total = float(model.total)
        self.potentials = [(tuple(f.domain.attributes), np.asarray(f.values))
                           for f in model.potentials.arrays.values()]
        self.marginals = [(tuple(f.domain.attributes), np.asarray(f.values))
                          for f in model.marginals.arrays.values()]
        self.cache = {}
        parents = {name:name for name in domain.names}
        def root(name):
            while parents[name] != name:
                name = parents[name]
            return name
        for names, _ in self.potentials:
            for name in names[1:]:
                parents[root(name)] = root(names[0])
        self.components = {name:root(name) for name in domain.names}

    def align(self, names, values, union):
        ordered = tuple(name for name in union if name in names)
        if names != ordered:
            values = values.transpose(tuple(names.index(name) for name in ordered))
        return values.reshape(tuple(self.domain.size(name) if name in names else 1
                                    for name in union))

    def combine(self, factors):
        union = tuple(name for name in self.domain.names
                      if any(name in names for names, _ in factors))
        result = sum(self.align(names, values, union) for names, values in factors)
        return union, result

    def __call__(self, clique):
        clique = tuple(clique)
        if clique in self.cache:
            return self.cache[clique]
        groups = {}
        for name in clique:
            groups.setdefault(self.components[name], []).append(name)
        if len(groups) > 1:
            result = np.ones(self.domain.shape(clique)) * self.total
            for names in groups.values():
                values = self(tuple(names)) / self.total
                shape = tuple(self.domain.size(name) if name in names else 1 for name in clique)
                result *= values.reshape(shape)
            self.cache[clique] = result
            return result
        for names, values in self.marginals:
            if set(clique) <= set(names):
                axes = tuple(i for i, name in enumerate(names) if name not in clique)
                result = values.sum(axis=axes)
                remaining = tuple(name for name in names if name in clique)
                result = result.transpose(tuple(remaining.index(name) for name in clique))
                self.cache[clique] = result
                return result
        component = self.components[clique[0]]
        component_names = {name for name in self.domain.names if self.components[name] == component}
        factors = [(names,values) for names,values in self.potentials
                   if any(name in component_names for name in names)]
        remaining = component_names - set(clique)
        while remaining:
            def cost(name):
                union = {n for names, _ in factors if name in names for n in names}
                return int(np.prod([self.domain.size(n) for n in union]))
            name = min(remaining, key=lambda n: (cost(n), self.domain.names.index(n)))
            relevant = [(names, values) for names, values in factors if name in names]
            factors = [(names, values) for names, values in factors if name not in names]
            if relevant:
                union, combined = self.combine(relevant)
                reduced = logsumexp(combined, axis=union.index(name))
                factors.append((tuple(n for n in union if n != name), reduced))
            remaining.remove(name)
        names, log_values = self.combine(factors)
        values = np.exp(log_values - logsumexp(log_values)) * self.total
        result = values.transpose(tuple(names.index(name) for name in clique))
        self.cache[clique] = result
        return result
