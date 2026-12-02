"""Exact normalized zCDP ledger for the Cartesian, one-attribute policy."""
from fractions import Fraction as F


def encode(x):
    return [x.numerator, x.denominator]


def decode(x):
    return F(*x)


class Ledger:
    def __init__(self, names, rho, mode):
        if mode not in ("scalar", "attribute"):
            raise ValueError("mode must be scalar or attribute")
        self.names = tuple(names)
        if not self.names or len(set(names)) != len(names):
            raise ValueError("nonempty unique attributes required")
        self.rho, self.mode = rho, mode
        self.used = {a: F(0) for a in names}
        self.scalar = F(0)
        self.events = []

    def remaining(self):
        if self.mode == "scalar":
            return {a: 1-self.scalar for a in self.names}
        return {a: 1-v for a,v in self.used.items()}

    def charge(self, kind, clique, cost, actual_rho):
        clique = tuple(clique)
        if kind not in ("warm", "select", "measure") or not clique or not set(clique) <= set(self.names):
            raise ValueError("invalid event")
        scope = self.names if kind == "select" else clique
        if kind == "select" and clique != self.names:
            raise ValueError("selection must charge all attributes")
        if cost <= 0 or abs(actual_rho-self.rho*float(cost)) > 1e-12*self.rho:
            raise ValueError("noise cost does not match exact ledger")
        new = {a: v+(cost if a in scope else 0) for a,v in self.used.items()}
        if max(new.values()) > 1 or (self.mode == "scalar" and self.scalar+cost > 1):
            raise ValueError("privacy cap exceeded")
        self.used = new
        self.scalar += cost
        self.events.append(dict(kind=kind, clique=list(clique), units=encode(cost), rho=actual_rho))

    def proposal(self, select, measure, candidates):
        """Public, transcript-dependent cost proposal; no true data is inspected."""
        r = self.remaining()
        # One-way candidates are always present, hence this is max_C Bmax(C).
        b = min(10*min(r.values()), max(r.values()))
        if b <= 0:
            return None
        final = b <= 2*(select+measure)
        s = b/10 if final else select
        costs = {}
        for cl in candidates:
            m = min(9*b/10, min(r[a]-s for a in cl)) if final else measure
            if m > 0 and all(s+(m if a in cl else 0) <= r[a] for a in self.names):
                costs[cl] = m
        if not costs:
            raise RuntimeError("no affordable candidate")
        return s, costs, final

    def report(self):
        return dict(mode=self.mode, rho=self.rho, names=list(self.names), events=self.events,
                    scalar_units=encode(self.scalar), attribute_units={a:encode(v) for a,v in self.used.items()},
                    scalar_rho=float(self.scalar)*self.rho,
                    max_attribute_rho=float(max(self.used.values()))*self.rho,
                    attribute_rho={a:float(v)*self.rho for a,v in self.used.items()})


def audit(report):
    """Independently recompute every prefix from serialized event charges."""
    names = tuple(report["names"])
    used = dict.fromkeys(names,F(0)); scalar=F(0)
    for e in report["events"]:
        x=decode(e["units"]); scope=tuple(e["clique"])
        assert x > 0 and set(scope) <= set(names)
        assert e["kind"] in ("warm","select","measure")
        if e["kind"] == "select": assert scope == names
        assert abs(e["rho"]-report["rho"]*float(x)) <= 1e-12*report["rho"]
        scalar += x
        for a in scope: used[a] += x
        assert max(used.values()) <= 1
        if report["mode"] == "scalar": assert scalar <= 1
    assert encode(scalar) == report["scalar_units"]
    assert {a:encode(v) for a,v in used.items()} == report["attribute_units"]
    assert abs(report["scalar_rho"]-float(scalar)*report["rho"]) <= 1e-14
    assert abs(report["max_attribute_rho"]-float(max(used.values()))*report["rho"]) <= 1e-14
    return dict(passed=True, events=len(report["events"]), scalar_rho=float(scalar)*report["rho"],
                max_attribute_rho=float(max(used.values()))*report["rho"])
