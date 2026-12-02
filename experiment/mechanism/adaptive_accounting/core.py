"""Adaptive policy AIM; scalar mode preserves the archived acquisition path."""
from collections import Counter
from fractions import Fraction as F
import hashlib
import math
import numpy as np
from experiment.mechanism import aim, pgm, policy
from .ledger import Ledger, audit
from .reference import projection
from .reference.model_guard import ModelGuard
from .reference_loader import load


def digest(values):
    return hashlib.sha256(np.asarray(values,dtype="<f8").tobytes()).hexdigest()


def run(true, domain, thresholds, rho, seed, *, mode, iters=1000,
        max_three_cells=256, max_model_mb=32, progress=None):
    if thresholds is None:
        raise ValueError("attribute accounting requires a Cartesian Blowfish policy")
    if not math.isfinite(rho) or rho <= 0 or iters < 1 or len(domain.names) < 3:
        raise ValueError("positive rho/iters and at least three attributes required")
    reference=load()
    rng=np.random.default_rng(seed)
    workload=domain.three_way()
    candidates=domain.one_way()+domain.two_way()+[cl for cl in workload if domain.cells(cl)<=max_three_cells]
    counts=Counter(a for cl in workload for a in cl)
    weights={cl:sum(counts[a] for a in cl) for cl in candidates}
    clique_sets={cl:frozenset(cl) for cl in candidates}
    graphs={}; noise_factors={}; measurements={}; releases=[]
    guard=ModelGuard(domain); total=true.total
    horizon=16*len(domain.names)
    nominal_select=(1-.90)*rho/horizon
    nominal_measure=.90*rho/horizon
    s_units=F(1,10*horizon); m_units=F(9,10*horizon)
    ledger=Ledger(domain.names,rho,mode)

    def graph_for(clique):
        if clique not in graphs:
            graphs[clique]=policy.graph(clique,domain,thresholds,"bounded")
            g=graphs[clique]
            noise_factors[clique]=math.sqrt(2/math.pi)*g.sensitivity*g.penalty
        return graphs[clique]

    def measure(clique, scale):
        graph=graph_for(clique)
        values=aim.noisy(true.marginal(clique),scale,rng,graph,"bounded")
        stddev=scale*graph.sensitivity
        releases.append(dict(clique=list(clique),sha256=digest(values),stddev=stddev,
                             sensitivity=graph.sensitivity))
        if clique in measurements: reference.merge(measurements[clique],values,stddev)
        else: measurements[clique]=aim.Measurement(values,stddev,graph)
        return graph.sensitivity,stddev

    for cl in domain.one_way():
        measure(cl,1/math.sqrt(2*nominal_measure))
        ledger.charge("warm",cl,m_units,nominal_measure)
    warm_rho=nominal_measure*len(domain.names)
    spent=warm_rho
    model=pgm.fit(measurements,total,iters,domain)
    history=[]
    while True:
        proposal=ledger.proposal(s_units,m_units,candidates)
        if proposal is None: break
        su,costs,final=proposal
        if mode == "scalar":
            select_rho,measure_rho,old_final=reference.round_budget(rho-spent,nominal_select,nominal_measure)
            if old_final != final: raise RuntimeError("scalar round decision differs from reference")
            float_costs={cl:measure_rho for cl in costs}
        else:
            select_rho=float(su)*rho if final else nominal_select
            float_costs={cl:(float(mu)*rho if final else nominal_measure) for cl,mu in costs.items()}
        proposed_clock=math.fsum((spent,select_rho,max(float_costs.values())))
        size_limit=max_model_mb*min(proposed_clock/rho,1.0)
        model_sets=[frozenset(cl) for cl in model.cliques]
        measured=list(measurements)
        allowed=[cl for cl in candidates if cl in costs and (
            any(clique_sets[cl]<=mc for mc in model_sets) or guard.size(measured+[cl])<=size_limit)]
        if not allowed: raise RuntimeError("no model-feasible affordable candidate")
        projector=projection.Projector(model,domain)
        scores=[]
        for cl in allowed:
            graph_for(cl)
            scale=1/math.sqrt(2*float_costs[cl])
            residual=float(np.abs(true.marginal(cl)-projector(cl)).sum())
            scores.append(weights[cl]*(residual-scale*noise_factors[cl]))
        scores=np.asarray(scores)
        epsilon=math.sqrt(8*select_rho)
        sensitivity_select=2*max(weights[cl] for cl in allowed)
        logits=epsilon*(scores-scores.max())/(2*sensitivity_select)
        probabilities=np.exp(logits)
        clique=allowed[rng.choice(len(allowed),p=probabilities/probabilities.sum())]
        ledger.charge("select",domain.names,su,select_rho)
        measure_rho=float_costs[clique]
        scale=1/math.sqrt(2*measure_rho)
        previous=projector(clique)
        sensitivity,stddev=measure(clique,scale)
        ledger.charge("measure",clique,costs[clique],measure_rho)
        model=pgm.fit(measurements,total,iters,domain,potentials=model.potentials)
        updated=projection.Projector(model,domain)(clique)
        change=float(np.abs(updated-previous).sum())
        expected_noise=scale*noise_factors[clique]
        anneal=bool(not final and change<=expected_noise)
        projected_spend=math.fsum((spent,select_rho,measure_rho))
        spent=(rho if final else projected_spend) if mode == "scalar" else projected_spend
        report=ledger.report()
        event=dict(round=len(history)+1,clique=list(clique),rho_select=select_rho,rho_measure=measure_rho,
                   rho_spent=spent,scalar_rho=report["scalar_rho"],max_attribute_rho=report["max_attribute_rho"],
                   final_round=final,annealed=anneal,measurement_stddev=stddev,sensitivity=sensitivity,
                   epsilon_select=epsilon,select_sensitivity=sensitivity_select,
                   expected_cell_l1=expected_noise,model_change_l1=change,candidate_count=len(allowed),
                   model_limit_mib=size_limit,model_size_mib=guard.size(list(measurements)),
                   proposed_acquisition_clock=proposed_clock)
        history.append(event)
        if progress: progress(event)
        if anneal:
            nominal_select*=4;nominal_measure*=4;s_units*=4;m_units*=4
        if final:
            if min(ledger.remaining().values()) != 0:
                raise RuntimeError("terminal round did not exhaust a budget")
            break
    final_model=pgm.fit(measurements,total,iters*5,domain,potentials=model.potentials)
    info=dict(mode=mode,initial_horizon=horizon,rho_warm=warm_rho,rounds=history,rho_used=spent,
              accounting=ledger.report(),releases=releases)
    audit(info["accounting"])
    # Pooled DP measurements are returned for postprocessing, never ground truth.
    return final_model,info,measurements
