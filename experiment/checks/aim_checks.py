"""Four-configuration AIM smoke check."""
import time

import numpy as np

from experiment.mechanism import aim, pgm
from experiment.mechanism.data import encode
from experiment.studies.policy_comparison.adult import encoding, policy_spec


def main():
    records, domain = encode(encoding)
    true = pgm.dataset(records, domain)
    for relation in ("bounded", "unbounded"):
        for measurement in ("standard", "policy"):
            started = time.time()
            model, selected = aim.run(
                true, domain, policy_spec.THRESHOLDS, 0.04, 0,
                relation=relation, measurement=measurement)
            error = np.abs(true.marginal(("age",))
                           - pgm.project(model, ("age",), domain)).sum() / true.total
            assert np.isfinite(error) and len(selected) == 10
            print(f"{relation:<9} {measurement:<8} age L1={error:.4f} "
                  f"{time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
