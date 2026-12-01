"""Privacy-critical ledger checks; no JAX, data, or fitting required."""
from copy import deepcopy
from itertools import combinations

from experiment.mechanism.exposure_accounting import BudgetPlan, Ledger, audit


def must_reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("invalid accounting operation was accepted")


def main():
    names = ("age", "income", "education", "hours")
    p = BudgetPlan(.01, names)
    assert p.cap == 200 and p.warm == 5 and p.select == p.measure == 9
    scalar, attribute = Ledger(p, "scalar"), Ledger(p, "attribute")
    for ledger in (scalar, attribute):
        for a in names:
            ledger.warm(a)
        for i in range(10):
            clique = names[:2] if i % 2 == 0 else names[2:]
            assert ledger.affordable(clique)
            ledger.selection()
            ledger.measurement(clique)
        audit(ledger.summary())
    assert scalar.scalar == p.cap and not scalar.affordable(names[:2])
    assert max(attribute.exposure.values()) == 140
    assert attribute.affordable(names[:2])
    # A measurement charges its full cost to each included attribute.
    assert attribute.exposure["age"] == p.warm + 10*p.select + 5*p.measure
    assert attribute.exposure["income"] == attribute.exposure["age"]
    before = deepcopy(scalar.summary())
    must_reject(lambda: scalar.measurement(names[:2]))
    assert scalar.summary() == before
    must_reject(lambda: attribute.affordable(("unknown",)))
    must_reject(lambda: attribute.affordable(("age", "age")))
    must_reject(lambda: BudgetPlan(0, names))
    must_reject(lambda: BudgetPlan(.01, ("age", "age")))
    must_reject(lambda: BudgetPlan(.01, names, 0))
    forged = deepcopy(attribute.summary())
    forged["events"][4]["scope"] = ["age"]
    must_reject(lambda: audit(forged))
    forged = deepcopy(attribute.summary())
    forged["attribute_units"]["age"] -= 1
    must_reject(lambda: audit(forged))
    # Overlap creates a bottleneck; changing columns does not split the cost.
    hub = Ledger(p, "attribute")
    for a in names:
        hub.warm(a)
    while hub.affordable(("age", "income")):
        hub.selection(); hub.measurement(("age", "income"))
    assert not hub.affordable(("age", "education"))
    audit(hub.summary())
    # Exhaust all feasible histories on a small 3-attribute case, not just
    # a single hand-picked schedule. Feasibility is determined before SELECT.
    plan = BudgetPlan(.01, ("a", "b", "c"), 2)
    candidates = list(combinations(plan.attributes, 2))
    start = Ledger(plan, "attribute")
    for a in plan.attributes:
        start.warm(a)
    stack = [start]
    states = set()
    terminal = 0
    while stack:
        ledger = stack.pop()
        key = tuple(ledger.exposure.values())
        if key in states:
            continue
        states.add(key)
        audit(ledger.summary())
        feasible = [cl for cl in candidates if ledger.affordable(cl)]
        if not feasible:
            terminal += 1
        for cl in feasible:
            child = deepcopy(ledger)
            child.selection(); child.measurement(cl)
            stack.append(child)
    assert terminal and len(states) > 3
    # For the actual 14-attribute, ten-round plan even a worst-case hub can
    # perform round 11 under exposure accounting; scalar stops at round 10.
    plan = BudgetPlan(.01, tuple(f"a{i}" for i in range(14)))
    ledger = Ledger(plan, "attribute")
    for a in plan.attributes:
        ledger.warm(a)
    for _ in range(11):
        assert ledger.affordable(plan.attributes[:2])
        ledger.selection(); ledger.measurement(plan.attributes[:2])
    assert max(ledger.exposure.values()) == 1396 < plan.cap == 1400
    assert not ledger.affordable(plan.attributes[:2])
    assert ledger.affordable(plan.attributes[2:4]) is False  # SELECT itself cannot fit.
    print({"ledger_checks": "passed", "exhaustive_states": len(states),
           "terminal_states": terminal, "worst_case_hub_rounds": 11})


if __name__ == "__main__":
    main()
