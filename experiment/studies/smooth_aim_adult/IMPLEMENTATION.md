# Measurement and fitting details

This implementation is opt-in. Existing AIM, adaptive AIM, PGM and policy code
are unchanged; the original adaptive mechanism supplies the vanilla control.

## What is smoothed
For a clique containing age, apply a padded convolution to the age axis and
identity to every other axis. This is one matrix A acting on the ordinary
clique histogram. Private-PGM compares A applied to its predicted histogram
with the noisy release; it never treats the blended counts as ordinary cells.
Every output column sums to one. The full joint domain is never constructed.

The exact bounded product-policy sensitivity is max over protected source and
target cells of ||A[:,source]-A[:,target]||2. Categorical substitutions are
included. For the public Adult age-only operator, sensitivities are .5 (width 3)
and .33072 (width 5). For age x income they rise to .86603 and .73951, respectively.
Those are computed values for this public graph, not fitted utility results.

## The explicit preference for smoothness
For each distinct measured age-containing clique, a second-difference operator
D maps ordinary counts to age curvature. The zero-valued public pseudo-observation
adds ||D x||2^2 / tau^2 to the fit loss. Tau depends only on public total, clique
shape, and the previously specified synthetic age generator. The three curvature
arms share this preference exactly. It is not evidence that real Adult is smooth.

This differs from the synthetic pilot's independently optimized quadratic
regularization strengths. Here the fixed Gaussian curvature preference is
specified before real-data outcomes, and serves as a concrete integrated method.
A failure would concern this integrated design, not all regularized smooth queries.

## Public noise surrogate used in selection
Let B be an orthonormal basis for zero-sum cell changes. Define H = B' A' A B
and R = B' D' D B. Generalized eigenvectors V satisfy V' H V = I and
V' R V = diag(gamma). Put T = B V. Conditional on public sum N, the local linear
reconstruction's noise covariance is

    sigma^2 T diag((1 + sigma^2 gamma/tau^2)^(-2)) T'.

Its expected cell L1 noise is sqrt(2/pi) times the sum of marginal standard
deviations. This is tested against direct matrix inversion and Monte Carlo.
The selection score keeps the original raw-cell discrepancy and subtracts this
public noise surrogate. Unknown bias and the PGM's joint constraints are not
included in the surrogate; final evaluation measures both effects.

For a Haney measurement, A' A is the grounded inverse Laplacian already supplied
by the repository policy implementation. The public total is imposed in the
curvature-arm surrogate and in every actual PGM fit.

## Privacy accounting
All arms use the same scalar zCDP ledger. Gaussian measurement cost is charged
with the actual operator sensitivity. The raw cell-discrepancy score has change
at most two per bounded substitution, conditional on previous releases, so the
existing exponential-selection accounting applies. No raw Adult counts enter
prior construction or noise prediction. Public regularizers, fitted-model
projections, saved potentials and synthetic sampling are postprocessing.

The experimental evaluation uses real counts only after fitting. As in the
repository's earlier studies, evaluation output is research ground truth and
is not itself claimed as a private release.
