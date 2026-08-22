"""The AIM select-measure-fit loop used by all four configurations.

The warm start measures every one-way marginal. Each of ten rounds privately
selects a two-way marginal, measures it with Gaussian noise, and refits a
Private-PGM model. ``bounded`` chooses replace-one-row versus add/remove-one-row
neighbours. ``use_policy`` chooses direct counts versus the Blowfish transform.

``run`` returns the fitted probabilistic model and the selected marginals. It
does not sample or save synthetic records. Budget is tracked in zCDP.
"""
import collections

import numpy as np

import pgm
import policy
from pgm import marginal

Cost = collections.namedtuple("Cost", "delta penalty")

# SELECT asks for the same true two-way marginals in every round and seed.
# ``mbi.Dataset.project`` rebuilds each histogram from the records, which is
# cheap on Adult but dominates larger datasets.  Keep one dataset's marginals
# in-process, pinning the object so its identity cannot be recycled.  This is
# internal data the mechanism already reads; it is neither released nor an
# additional privacy cost.
_TRUE = {"key": None, "marg": {}}


def true_marginal(true, S, dom):
    """Return an exact true marginal, cached by dataset identity and schema."""
    key = (id(true), dom)
    if _TRUE["key"] != key:
        _TRUE.update(key=key, marg={}, data=true)
    if S not in _TRUE["marg"]:
        _TRUE["marg"][S] = marginal(true, S, dom)
    return _TRUE["marg"][S]


def sensitivity(bounded):
    """L2 sensitivity of releasing a raw marginal.

    unbounded  a record is added or removed, so x moves by e_u        -> 1
    bounded    n is fixed, so a record moves: x moves by e_u - e_v    -> sqrt(2)
    """
    return np.sqrt(2.0) if bounded else 1.0


def cells(S, dom):
    return dom.cells(S)


def score_sensitivity(graphs, bounded):
    """L1 sensitivity of SELECT's quality score.

    Adding or removing a record moves one cell by 1, so one L1 term moves by 1.
    Any substitution -- whether bounded DP's, or a policy's move along a graph
    edge -- moves two cells by 1 each, hence 2.
    """
    return 2.0 if (graphs or bounded) else 1.0


def cost(S, G, dom, bounded):
    """Noise multiplier, and expected L1 reconstruction error at unit sigma.

    Standard-DP AIM releases the marginal itself: one noisy cell per cell.  Under a
    policy it releases x_G instead, so the multiplier is the policy sensitivity
    and the error term is spec 6.2's generalised penalty.
    """
    return (Cost(sensitivity(bounded), cells(S, dom)) if G is None
            else Cost(G.delta, G.penalty))


def measure(x, sigma, rng, G=None, bounded=False):
    """Noisy measurement of a marginal.

    Every record contributes a count of one to exactly one cell, so the whole
    marginal costs the same as a single cell would.  That is why AIM measures
    entire marginals, and why the shape of S does not affect the noise level.

    Under a policy the released quantity is x_G = P_G^-1 x -- weights on the
    policy graph's edges, not counts on its cells -- and the noise goes on
    there, where it stays isotropic.  It is never reconstructed back to cells.
    """
    if G is None:
        return x + rng.normal(0, sigma * sensitivity(bounded), size=x.shape)
    xg = G.transform(x)
    return xg + rng.normal(0, sigma * G.delta, size=xg.shape)


def select(true, model, dom, sigma, eps, rng, graphs=None, bounded=False):
    """Exponential mechanism over the candidate marginals.

    AIM's quality score, equation (1):

        q_r = w_r ( ||M_r(D) - M_r(model)||_1  -  sqrt(2/pi) sigma n_r )

    The first term is how badly the current model explains marginal r.  The
    second is what measuring it would cost anyway: sqrt(2/pi)*sigma_eff is the
    expected absolute error of one Gaussian draw, and n_r is the cell count, so
    it discounts marginals that are large enough for the noise to swamp the
    gain.  All workload weights w_r are 1 here.
    """
    cands = dom.candidates()
    q = []
    for S in cands:
        c = cost(S, graphs.get(S) if graphs else None, dom, bounded)
        q.append(np.abs(true_marginal(true, S, dom)
                        - marginal(model, S, dom)).sum()
                 - np.sqrt(2.0 / np.pi) * sigma * c.delta * c.penalty)
    q = np.array(q)
    p = np.exp(eps * (q - q.max()) / (2 * score_sensitivity(graphs, bounded)))
    return cands[rng.choice(len(cands), p=p / p.sum())]


def run(true, dom, pol, rho, seed, rounds=10, iters=1000, use_policy=False,
        bounded=False):
    """One AIM run.

    `true` is an mbi Dataset.  Returns the fitted model -- not a joint: it is
    only ever asked for marginals, and materialising it would put the domain
    product back in memory.  `pgm.marginal` reads it the same way it reads the
    data.
    """
    rng = np.random.default_rng(seed)
    n = pgm.total(true)

    # The graphs cost no budget: they depend only on the policy, never the
    # data.  Cached, so a sweep in one process pays the build cost once.
    one_way, cands = dom.one_way(), dom.candidates()
    graphs = ({S: policy.graph(S, dom, pol, bounded) for S in one_way + cands}
              if use_policy else None)

    # budget: 10% warm start, 90% split across rounds, each round half to
    # SELECT and half to MEASURE.  Under unbounded DP the warm start also pays
    # for `n`, so it is split one extra way.
    releases = len(one_way) if bounded else len(one_way) + 1
    rho_warm = 0.10 * rho / releases
    rho_round = 0.90 * rho / rounds
    sigma_warm = 1.0 / np.sqrt(2 * rho_warm)
    sigma_meas = 1.0 / np.sqrt(2 * (rho_round / 2))
    eps_select = np.sqrt(8 * (rho_round / 2))

    # Under bounded DP n is fixed and public.  Under unbounded it is exactly
    # what differs between neighbours, so it costs budget: sensitivity 1, since
    # a bottom edge adds or removes one record and no other edge changes it.
    n_hat = n if bounded else n + rng.normal(0, sigma_warm)

    meas, scales, repeats = {}, {}, {}
    for S in one_way:
        G = graphs.get(S) if graphs else None
        meas[S] = measure(true_marginal(true, S, dom), sigma_warm, rng, G,
                          bounded)
        scales[S] = sigma_warm * cost(S, G, dom, bounded).delta
        repeats[S] = 1

    # Mirror descent starts from zero potentials, i.e. the uniform joint --
    # the same start the dense fit was handed explicitly.
    model = pgm.fit(meas, scales, n_hat, iters, dom, graphs)

    picked = []
    for t in range(rounds):
        S = select(true, model, dom, sigma_meas, eps_select, rng, graphs,
                   bounded)
        picked.append(S)
        G = graphs.get(S) if graphs else None
        y = measure(true_marginal(true, S, dom), sigma_meas, rng, G, bounded)
        if S in meas:
            # averaging k equal-variance measurements divides the noise by sqrt(k)
            meas[S] = (meas[S] * repeats[S] + y) / (repeats[S] + 1)
            repeats[S] += 1
        else:
            meas[S], repeats[S] = y, 1
        scales[S] = (sigma_meas * cost(S, G, dom, bounded).delta
                     / np.sqrt(repeats[S]))
        model = pgm.fit(meas, scales, n_hat, iters, dom, graphs,
                        potentials=model.potentials)

    return pgm.fit(meas, scales, n_hat, iters * 5, dom, graphs,
                   potentials=model.potentials), picked


if __name__ == "__main__":
    import time

    from data import encode
    from policy import make_policy
    from policy_comparison.adult import encoding, policy_spec

    recs, dom = encode(encoding)
    pol = make_policy(dom, policy_spec.THRESHOLDS)
    true = pgm.dataset(recs, dom)
    n = pgm.total(true)
    for rho in (0.01, 0.04):
        for use_policy in (False, True):
            t = time.time()
            m, p = run(true, dom, pol, rho, 0, use_policy=use_policy)
            age = dom.axis("age")
            education = dom.axis("education.num")
            income = dom.axis("income")
            e1 = np.abs(marginal(true, (age,), dom)
                        - marginal(m, (age,), dom)).sum() / n
            e3 = np.abs(marginal(true, (age, education, income), dom)
                        - marginal(m, (age, education, income), dom)).sum() / n
            print(f"rho={rho:<7} policy={str(use_policy):<6} "
                  f"{time.time()-t:5.1f}s  "
                  f"age-1way L1={e1:.4f}  3way L1={e3:.4f}  distinct={len(set(p))}")
