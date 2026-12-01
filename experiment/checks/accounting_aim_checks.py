"""Small-data parity with unchanged baseline and cross-arm prefix checks."""
import numpy as np
import pandas as pd

from experiment.mechanism import aim, accounting_aim, pgm
from experiment.mechanism.data import Domain
from experiment.mechanism.exposure_accounting import audit


def main():
    domain = Domain("accounting_check", ("a", "b", "c", "d"), (4, 3, 2, 2),
                    ((0, 4, 1), None, None, None))
    rng = np.random.default_rng(193)
    values = np.column_stack([rng.integers(n, size=200) for n in domain.sizes])
    true = pgm.dataset(pd.DataFrame(values, columns=domain.names), domain)
    thresholds = {"a": 1}
    checks = []
    for seed in (7, 19):
        original, original_selected = aim.run(
            true, domain, thresholds, .01, seed, relation="bounded",
            measurement="policy", rounds=10, iters=20)
        scalar, selected, scalar_info = accounting_aim.run(
            true, domain, thresholds, .01, seed, mode="scalar", iters=20)
        assert selected == original_selected
        worst = max(float(np.max(np.abs(pgm.project(original, cl, domain)
                                        - pgm.project(scalar, cl, domain))))
                    for cl in domain.one_way()+domain.two_way()+domain.three_way())
        assert worst < 1e-10, worst
        attribute, extra, attr_info = accounting_aim.run(
            true, domain, thresholds, .01, seed, mode="attribute", iters=20)
        assert extra[:10] == selected
        prefix_length = len(domain.names)+10
        assert attr_info["release_sha256"][:prefix_length] == scalar_info["release_sha256"]
        assert len(extra) >= 10
        assert all(np.isfinite(pgm.project(attribute, cl, domain)).all()
                   for cl in domain.three_way())
        assert len(scalar_info["accounting"]["events"]) == len(domain.names)+20
        assert len(attr_info["accounting"]["events"]) == len(domain.names)+2*len(extra)
        audit(scalar_info["accounting"]); audit(attr_info["accounting"])
        checks.append({"seed": seed, "scalar_rounds": len(selected),
                       "attribute_rounds": len(extra), "baseline_max_difference": worst})
    try:
        accounting_aim.run(true, domain, thresholds, .01, 1, relation="unbounded")
    except ValueError:
        pass
    else:
        raise AssertionError("unbounded privacy was incorrectly accepted")
    print({"integration_checks": "passed", "cases": checks}, flush=True)


if __name__ == "__main__":
    main()
