"""Meaningful algebraic, adaptive-reference and checkpoint regression checks."""
import argparse
import itertools
import json
from fractions import Fraction as F
from pathlib import Path
import tempfile
from . import common
from experiment.mechanism.adaptive_accounting.ledger import Ledger,audit


def algebra():
    names=("a","b","c")
    candidates=[(a,) for a in names]+list(itertools.combinations(names,2))+[names]
    reached=set();terminal=0
    def walk(used,scalar):
        nonlocal terminal
        key=(tuple(used.values()),scalar)
        if key in reached: return
        reached.add(key)
        l=Ledger(names,.01,"attribute");l.used=used;l.scalar=scalar
        p=l.proposal(F(1,100),F(9,100),candidates)
        if p is None:
            assert min(l.remaining().values())==0;return
        s,costs,final=p
        for cl,m in costs.items():
            nxt=Ledger(names,.01,"attribute");nxt.used=used.copy();nxt.scalar=scalar
            nxt.charge("select",names,s,.01*float(s));nxt.charge("measure",cl,m,.01*float(m))
            if final:
                assert min(nxt.remaining().values())==0;terminal+=1
            else: walk(nxt.used,nxt.scalar)
    walk(dict.fromkeys(names,F(0)),F(0))
    l=Ledger(names,.01,"scalar")
    l.charge("warm",("a",),F(1,10),.001)
    s,mc,final=l.proposal(F(1,20),F(9,20),candidates)
    assert final and s==F(9,100) and set(mc.values())=={F(81,100)}
    report=l.report();audit(report)
    bad=json.loads(json.dumps(report));bad["events"][0]["units"]=[2,1]
    try: audit(bad)
    except AssertionError: pass
    else: raise AssertionError("audit accepted invalid cost")
    pin=json.loads((common.STUDY/"reference_sources.json").read_text())
    for name,sha in pin["sha256"].items():
        assert common.sha(common.ROOT/"experiment/mechanism/adaptive_accounting/reference"/name)==sha
    from experiment.studies.attribute_accounting.common import fingerprint
    assert fingerprint()=="8207e1de4002587b1b01f81dfbc45e0da4c4263d600c2c359d7ff24f94bf0a46"
    return dict(passed=True,reachable_states=len(reached),terminal_outcomes=terminal,
                reference_bytes_verified=True,fixed_study_identity_preserved=True)


def integration():
    import numpy as np
    import pandas as pd
    from experiment.mechanism import aim,pgm
    from experiment.mechanism.data import Domain
    from experiment.mechanism.adaptive_accounting import core
    from experiment.mechanism.adaptive_accounting.reference import projection
    from . import checkpoint
    dom=Domain("adaptive_check",("a","b","c","d"),(4,3,2,2))
    rng=np.random.default_rng(193)
    rows=np.column_stack([rng.integers(n,size=200) for n in dom.sizes])
    true=pgm.dataset(pd.DataFrame(rows,columns=dom.names),dom);thresholds={"a":1}
    cases=[]
    for seed in (7,19):
        scalar,info,measurements=core.run(true,dom,thresholds,.01,seed,mode="scalar",iters=20)
        original,old=core.load().run(true,dom,thresholds,.01,seed,iters=20,max_three_cells=256,max_model_mb=32)
        assert [e["clique"] for e in info["rounds"]]==[e["clique"] for e in old["rounds"]]
        for new,ref in zip(info["rounds"],old["rounds"]):
            for field in ref: assert new[field]==ref[field],(field,new[field],ref[field])
        project=projection.Projector(scalar,dom)
        worst=max(float(np.max(np.abs(project(cl)-pgm.project(original,cl,dom))))
                  for cl in dom.one_way()+dom.two_way()+dom.three_way())
        assert worst<1e-9,worst
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"state.npz";checkpoint.save(path,scalar,measurements)
            loaded,pooled=checkpoint.load(path,dom,thresholds)
            restored=projection.Projector(loaded,dom)
            assert all(np.array_equal(project(cl),restored(cl)) for cl in dom.three_way())
            assert all(np.array_equal(s.values,pooled[cl].values) and s.stddev==pooled[cl].stddev
                       for cl,s in measurements.items())
        treatment,extra,_=core.run(true,dom,thresholds,.01,seed,mode="attribute",iters=20)
        audit(info["accounting"]);audit(extra["accounting"])
        for state in (info,extra):
            assert len(state["accounting"]["events"])==len(dom.names)+2*len(state["rounds"])
            for e in state["rounds"]:
                assert abs(e["epsilon_select"]**2/8-e["rho_select"])<1e-12
                assert abs(e["sensitivity"]**2/(2*e["measurement_stddev"]**2)-e["rho_measure"])<1e-12
                assert e["model_size_mib"]<=32
        assert all(np.isfinite(projection.Projector(treatment,dom)(cl)).all() for cl in dom.three_way())
        cases.append(dict(seed=seed,scalar_rounds=len(info["rounds"]),attribute_rounds=len(extra["rounds"]),
                          reference_max_difference=worst,checkpoint_exact=True))
    return dict(passed=True,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--integration",action="store_true");args=p.parse_args()
    result={"algebra":algebra()}
    if args.integration: result["integration"]=integration()
    print(json.dumps(result,indent=2),flush=True)
    if args.integration: common.save(common.STUDY/"results/validation.json",result)
