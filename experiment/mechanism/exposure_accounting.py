"""Exact-budget accounting for the bounded, one-attribute product policy.

This module does not access data or implement a new privacy definition.
All selection steps are conservatively charged to every attribute. Integer
units implement the baseline's public 10/45/45 split without rounding a cap.
"""
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class BudgetPlan:
    rho: float
    attributes: tuple
    baseline_rounds: int = 10
    cap: int = field(init=False)
    warm: int = field(init=False)
    select: int = field(init=False)
    measure: int = field(init=False)

    def __post_init__(self):
        if not math.isfinite(self.rho) or self.rho <= 0:
            raise ValueError("rho must be positive and finite")
        if len(self.attributes) < 2 or len(set(self.attributes)) != len(self.attributes):
            raise ValueError("need at least two unique attributes")
        if any(not isinstance(a, str) or not a for a in self.attributes):
            raise ValueError("attribute names must be nonempty strings")
        if not isinstance(self.baseline_rounds, int) or self.baseline_rounds < 1:
            raise ValueError("baseline_rounds must be a positive integer")
        cap = math.lcm(10 * len(self.attributes), 20 * self.baseline_rounds)
        object.__setattr__(self, "cap", cap)
        object.__setattr__(self, "warm", cap // (10 * len(self.attributes)))
        object.__setattr__(self, "select", 9 * cap // (20 * self.baseline_rounds))
        object.__setattr__(self, "measure", 9 * cap // (20 * self.baseline_rounds))
        assert len(self.attributes) * self.warm + self.baseline_rounds * (
            self.select + self.measure) == self.cap

    def rho_for(self, units):
        return self.rho * units / self.cap


class Ledger:
    """Predictable filter; feasibility is checked before a private operation."""

    def __init__(self, plan, mode):
        if mode not in {"scalar", "attribute"}:
            raise ValueError("mode must be scalar or attribute")
        self.plan = plan
        self.mode = mode
        self.scalar = 0
        self.exposure = dict.fromkeys(plan.attributes, 0)
        self.events = []

    def _scope(self, scope):
        scope = tuple(scope)
        if not scope or len(set(scope)) != len(scope) or not set(scope) <= self.exposure.keys():
            raise ValueError("scope must contain unique, known attributes")
        return scope

    def affordable(self, clique):
        """Can both SELECT (all attributes) and MEASURE (clique) fit?"""
        clique = self._scope(clique)
        p = self.plan
        if self.mode == "scalar":
            return self.scalar + p.select + p.measure <= p.cap
        return all(value + p.select + (p.measure if a in clique else 0) <= p.cap
                   for a, value in self.exposure.items())

    def _charge(self, kind, scope, units):
        scope = self._scope(scope)
        if self.mode == "scalar":
            feasible = self.scalar + units <= self.plan.cap
        else:
            feasible = all(self.exposure[a] + units <= self.plan.cap for a in scope)
        if not feasible:
            raise ValueError("operation would exceed the privacy cap")
        self.scalar += units
        for a in scope:
            self.exposure[a] += units
        self.events.append({"kind": kind, "scope": list(scope), "units": units})

    def warm(self, attribute):
        self._charge("warm", (attribute,), self.plan.warm)

    def selection(self):
        self._charge("select", self.plan.attributes, self.plan.select)

    def measurement(self, clique):
        self._charge("measure", clique, self.plan.measure)

    def summary(self):
        p = self.plan
        return {
            "mode": self.mode, "rho_cap": p.rho, "attributes": list(p.attributes),
            "baseline_rounds": p.baseline_rounds, "cap_units": p.cap,
            "warm_units": p.warm, "select_units": p.select, "measure_units": p.measure,
            "scalar_units": self.scalar, "attribute_units": dict(self.exposure),
            "scalar_rho": p.rho_for(self.scalar),
            "max_attribute_rho": p.rho_for(max(self.exposure.values())),
            "attribute_rho": {a: p.rho_for(v) for a, v in self.exposure.items()},
            "events": list(self.events),
        }


def audit(summary):
    """Recompute every charge and cap independently of the recorded totals."""
    p = BudgetPlan(summary["rho_cap"], tuple(summary["attributes"]),
                   summary["baseline_rounds"])
    if summary["mode"] not in {"scalar", "attribute"}:
        raise ValueError("unknown accounting mode")
    for name, expected in [("cap_units", p.cap), ("warm_units", p.warm),
                           ("select_units", p.select), ("measure_units", p.measure)]:
        if summary[name] != expected:
            raise ValueError("recorded public budget plan differs")
    total = 0
    exposure = dict.fromkeys(p.attributes, 0)
    expected_units = {"warm": p.warm, "select": p.select, "measure": p.measure}
    for event in summary["events"]:
        scope = tuple(event["scope"])
        kind = event["kind"]
        if kind not in expected_units or event["units"] != expected_units[kind]:
            raise ValueError("invalid event cost")
        if not scope or len(set(scope)) != len(scope) or not set(scope) <= exposure.keys():
            raise ValueError("invalid event scope")
        if kind == "select" and set(scope) != set(p.attributes):
            raise ValueError("selection must charge all attributes")
        if kind == "warm" and len(scope) != 1:
            raise ValueError("warm-start event must be a one-way release")
        total += event["units"]
        for a in scope:
            exposure[a] += event["units"]
        charged = total if summary["mode"] == "scalar" else max(exposure.values())
        if charged > p.cap:
            raise ValueError("privacy cap exceeded in event history")
    if total != summary["scalar_units"] or exposure != summary["attribute_units"]:
        raise ValueError("reported totals do not match event history")
    for name, expected in [("scalar_rho", p.rho_for(total)),
                           ("max_attribute_rho", p.rho_for(max(exposure.values())))]:
        if not math.isclose(summary[name], expected, rel_tol=1e-12, abs_tol=0):
            raise ValueError("reported rho does not match units")
    if summary["attribute_rho"] != {a: p.rho_for(v) for a, v in exposure.items()}:
        raise ValueError("attribute rho does not match units")
    return {"valid": True, "events": len(summary["events"]),
            "scalar_units": total, "max_attribute_units": max(exposure.values()),
            "cap_units": p.cap}
