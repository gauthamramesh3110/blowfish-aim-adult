"""Hand-computable statistical and provenance checks without any model fit."""
import copy
import math

from experiment.studies.attribute_accounting.analyze import paired_statistics
from experiment.studies.attribute_accounting import common


def main():
    common.assert_baseline_unchanged()
    ratio, interval, log = paired_statistics([{"ratio":.8}])
    assert math.isclose(ratio,.8) and interval is None and len(log)==1
    ratio, interval, log = paired_statistics([{"ratio":.9}]*20,infer=True)
    assert math.isclose(ratio,.9)
    assert all(math.isclose(x,.9) for x in interval)
    ratio, interval, log = paired_statistics([{"ratio":.5},{"ratio":2.0}])
    assert math.isclose(ratio,1.0) and interval is None
    # Geometric ratios must not be replaced with arithmetic averages.
    assert not math.isclose(ratio,1.25)
    for bad in ([],[{"ratio":0}],[{"ratio":float("nan")}],[{"ratio":-1}]):
        try:
            paired_statistics(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid statistical input accepted")
    cfg=common.config()
    assert len(cfg["confirmation"]["seeds"])==20
    assert not set(cfg["confirmation"]["seeds"]) & set(cfg["pilot"]["seeds"])
    assert common.fingerprint()==common.fingerprint()
    assert common.BASE==cfg["baseline_commit"]
    print({"study_checks":"passed","confirmation_fits":240,"pilot_pairs":1})


if __name__=="__main__":
    main()
