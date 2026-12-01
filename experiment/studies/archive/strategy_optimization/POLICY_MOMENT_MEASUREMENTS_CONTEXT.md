# Context: policy-aware moment measurements for count accuracy

Date: 2026-10-13

Status: analytically checked toy example and proposed research direction.
Independent contrast-weight optimization has not been implemented or tested
on Adult or Diabetes. The completed study is documented in [REPORT.md](REPORT.md).

## Research question

Can we measure linear statistics whose sensitivity decreases under the
Blowfish policy, then reconstruct individual three-way counts more accurately
than direct bounded-DP histogram measurements, while retaining range utility?

Relaxing privacy enlarges the feasible mechanism set. It does not automatically
improve the sensitivity or accuracy of a particular measurement strategy.
For a direct histogram, a protected move changes two cells by -1 and +1;
its L2 sensitivity remains sqrt(2). Our bounded raw-L1 SELECT score also
retains sensitivity 2.

The opportunity is to choose weighted linear contrasts that exploit the policy
and optimize their **reconstructed count error**, rather than sensitivity alone.
Merely scaling a query down is ineffective: the inverse scales its noise back up.

## Analytically checked three-bin example

Assume a bounded database with public total N and policy graph 1 <-> 2 <-> 3.
Only adjacent-bin record substitutions are directly protected. Write the
histogram as x = (x1, x2, x3). Measure:

```text
q1 = (x3 - x1) / sqrt(2)
q2 = (x1 - 2*x2 + x3) / (sqrt(6) * 3^(1/4))
```

Let A be the two-row matrix of these query coefficients. Its joint L2 sensitivity
is calculated from column differences, not from separate scalar sensitivities:

```text
Delta_G(A)^2 = max over protected (i,j) of ||A[:,i] - A[:,j]||_2^2
             = (1 + sqrt(3)) / 2
Delta_G(A)   = 1.16877089448

Delta_DP(A)  = sqrt(2) = 1.41421356237
```

For measurement budget rho, release

```text
y = A*x + Normal(0, Delta_G(A)^2 / (2*rho) * I_2)
x_hat = (N/3) * ones(3) + A^+ * y
```

Here A^+ is the Moore-Penrose pseudoinverse. The two moments and public total
recover every count exactly in the absence of noise. No histogram information
is discarded, and reconstruction is unbiased. The reconstructed covariance is

```text
C = Delta_G(A)^2 / (2*rho) * A^+ * (A^+)^T
```

The following values were checked numerically with exact matrix reconstruction:

| Quantity | Weighted moments under Blowfish | Direct bounded-DP counts, using the public total |
| --- | --- | --- |
| Variance of x1 | 0.5386751346 / rho | (2/3) / rho |
| Variance of x2 | 0.7886751346 / rho | (2/3) / rho |
| Variance of x3 | 0.5386751346 / rho | (2/3) / rho |
| Sum of expected squared count errors | 1.8660254038 / rho | 2 / rho |

The DP comparator adds independent Gaussian noise with variance 1/rho to
each count, then removes the noisy total direction using the known N.
The moment strategy reduces total expected squared count error by **6.6987%**.
Endpoint counts improve, but the middle count worsens relative to that comparator.

This establishes a possible average count-accuracy gain after accounting for
reconstruction. It does not establish improvement for every cell, optimality
against all DP mechanisms, or an empirical three-way L1 gain on either dataset.

## Relationship to the completed implementation

Our Blowfish implementation already measures transformed linear queries;
it does not simply perturb the raw histogram cells. The optimized strategy
uses the policy-graph eigenbasis and searches nine graph-to-isotropic covariance
mixtures:

```text
0, .025, .05, .1, .2, .4, .6, .8, 1
```

It constrains per-measurement range-noise SD and uses a cell/range SD objective.
The completed confirmation found little additional benefit from this restricted
search, although richer three-way candidates and budget reallocation helped.

The toy example is a demonstration of the principle, not a fundamentally new
measurement family: its covariance is representable by a continuously weighted
version of the existing spectral family. The research extension is to optimize
contrast weights independently, or eventually a broader strategy, rather than
restrict all spectral directions to one mixture parameter.

## Proposed next experiment

For each eligible selected three-way marginal:

1. Construct a public contrast basis from its existing policy graph, retaining
   the full nonconstant subspace under bounded adjacency.
2. Independently optimize contrast weights using exact protected-edge
   sensitivity and reconstructed count error. For Gaussian unbiased
   reconstruction, expected cell L1 is
   `sqrt(2/pi) * sum_i sqrt(C[i,i])`; squared error is `trace(C)`.
3. Constrain reconstructed one-way range-noise readouts to preserve the desired
   tradeoff. These public surrogate constraints do not guarantee final PGM range
   accuracy.
4. Release the calibrated moments and fit the PGM in the actual measurement
   space, with correct Gaussian standard deviations.
5. Compare with graph3, the nine-mixture optimized3, and matched standard3,
   keeping candidates, budget shares, rounds, model caps and fitting settings
   equal. Evaluate full three-way L1 and range MAE separately.

A first extension should retain all nonconstant directions, avoiding truncation
bias as a confounder. Selecting only some modes would add a separate
bias-versus-noise question. An orthonormal change of basis alone preserves L2
distances; improvements must come from weighting, covariance design or a
separately justified information reduction.

This is a proposal, not a validated Adult/Diabetes improvement. Public strategy
design must depend on the declared domain, policy and workload; any use of
private data to choose weights or modes needs privacy accounting.

## Source and continuity

[Haney, Machanavajjhala and Ding, Design of Policy-Aware Differentially Private
Algorithms](https://arxiv.org/html/1404.3722), especially Section 4.1, motivates
answering alternative strategy queries and accounting for reconstruction error.
The Gaussian L2 calculations above are the analytic example checked in this
conversation, not a quoted result from that paper.

See [README.md](README.md) for existing mechanisms and reproduction commands,
and [PROTOCOL.md](PROTOCOL.md) for the completed experimental design.
