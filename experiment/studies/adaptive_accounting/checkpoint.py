"""Lossless, non-pickle archive of pooled DP measurements and fitted state."""
import json
from pathlib import Path
import jax.numpy as jnp
import numpy as np
from mbi import CliqueVector, Factor, MarkovRandomField
from experiment.mechanism import aim,pgm,policy


def save(path,model,measurements):
    arrays={};meta={"schema":1,"total":float(model.total),"measurements":[],"vectors":{}}
    for i,(cl,state) in enumerate(measurements.items()):
        key=f"measurement_{i}";arrays[key]=np.asarray(state.values)
        meta["measurements"].append(dict(clique=list(cl),key=key,stddev=state.stddev,repeats=state.repeats))
    for name in ("potentials","marginals"):
        vec=getattr(model,name);items=[]
        for i,(cl,factor) in enumerate(vec.arrays.items()):
            key=f"{name}_{i}";arrays[key]=np.asarray(factor.values)
            items.append(dict(clique=list(cl),attributes=list(factor.domain.attributes),key=key))
        meta["vectors"][name]=dict(cliques=[list(cl) for cl in vec.cliques],items=items)
    arrays["metadata"]=np.asarray(json.dumps(meta))
    path=Path(path);tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**arrays);tmp.replace(path)


def load(path,domain,thresholds):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["schema"]!=1: raise ValueError("unknown checkpoint schema")
        measurements={}
        for row in meta["measurements"]:
            cl=tuple(row["clique"])
            measurements[cl]=aim.Measurement(z[row["key"]].copy(),row["stddev"],
                policy.graph(cl,domain,thresholds,"bounded"),row["repeats"])
        dom=pgm.mbi_domain(domain);vectors={}
        for name,vec in meta["vectors"].items():
            arrays={tuple(row["clique"]):Factor(dom.project(tuple(row["attributes"])),
                    jnp.asarray(z[row["key"]])) for row in vec["items"]}
            vectors[name]=CliqueVector(dom,[tuple(cl) for cl in vec["cliques"]],arrays)
        return MarkovRandomField(total=meta["total"],**vectors),measurements
