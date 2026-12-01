"""Focused validation of unmeasured 3-way queries in constrained generation."""
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from mbi import Factor
from experiment.mechanism import aim, pgm, projection
from experiment.mechanism.data import Domain
from experiment.studies.archive.age_partition.run import cached_graph, fit

def main():
    domain=Domain("validation",("age","category","binary"),(5,3,2))
    groups=np.array([0,0,1,1,1])
    age_category=np.array([[1.,2,3],[2,4,1],[4,1,2],[3,3,2],[2,5,4]])
    category_binary=np.array([[2.,1],[1,4],[3,2]])
    x=age_category[:,:,None]*category_binary[None,:,:]
    total=float(x.sum())
    totals=np.bincount(groups,weights=x.sum(axis=(1,2)))
    cliques=domain.one_way()+[("age","category"),("category","binary")]
    states={}
    for clique in cliques:
        axis=clique.index("age") if "age" in clique else -1
        graph=cached_graph(domain.shape(clique),axis,tuple(groups) if axis>=0 else (),True)
        keep=tuple(domain.names.index(name) for name in clique)
        remove=tuple(i for i in range(3) if i not in keep)
        counts=x.sum(axis=remove) if remove else x
        states[clique]=aim.Measurement(graph.transform(counts),1.,graph)
        factor=Factor(pgm.mbi_domain(domain).project(clique),jnp.asarray(counts))
        query=pgm.policy_query(graph)
        grad=jax.grad(lambda z:jnp.sum(query(Factor(factor.domain,z))**2))(factor.values)
        np.testing.assert_allclose(np.asarray(grad).ravel(),2*graph.matrix.T@graph.transform(counts),atol=1e-8)
    model=fit(states,total,1500,domain,"age",groups,totals)
    projector=projection.Projector(model,domain)
    max_difference=0.
    for clique in [("age",),("age","binary"),domain.names]:
        actual=np.asarray(pgm.project(model,clique,domain))
        fast=projector(clique)
        max_difference=max(max_difference,float(np.abs(actual-fast).max()))
        np.testing.assert_allclose(actual,fast,rtol=1e-9,atol=1e-8)
    np.testing.assert_allclose(np.bincount(groups,weights=projector(("age",))),totals,atol=1e-8)
    joint=projector(domain.names)
    np.testing.assert_allclose(joint.sum(),total,atol=1e-8)
    np.testing.assert_allclose(joint.sum(axis=(1,2)),projector(("age",)),atol=1e-8)
    np.testing.assert_allclose(joint,x,rtol=1e-3,atol=.02)
    # Changing one protected row preserves component totals; changing groups does not.
    graph=cached_graph((5,3,2),0,tuple(groups),True)
    measured=np.linalg.norm(graph.matrix@graph.edges.toarray(),axis=0).max()
    np.testing.assert_allclose(measured,graph.sensitivity,rtol=1e-10)
    result={"passed":True,"checks":["query adjoints","unmeasured age-by-binary projection",
        "unmeasured three-way projection","consistent potentials and marginals",
        "exact component totals","exact protected-edge sensitivity","noiseless chain recovery"],
        "maximum_numpy_vs_jax_projection_difference":max_difference,
        "maximum_joint_recovery_error":float(np.abs(joint-x).max())}
    Path("experiment/studies/archive/age_partition/validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    main()
