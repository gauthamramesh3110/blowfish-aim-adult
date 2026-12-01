# Estimating the Age Measurement Budget Under Blowfish Privacy

Date: 26 October 2026  
Scope: age-only distance-threshold policy, theta = 1 encoded bin, Adult and BRFSS Diabetes.  
Status: analytical allocation estimate with public numerical verification. No new AIM fits or private-data experiments were run for this report.

## 1. Purpose and main result

We want to preserve the standard-DP baseline's age-range accuracy while moving part of the age measurement budget to income, or to selected joint measurements.

For a fixed, unbiased linear Gaussian measurement-and-reconstruction procedure, the expected average absolute range error is

\[
\mathbb E[\operatorname{RangeMAE}(b)] = \frac{c_G}{\sqrt b}.
\]

Here, \(b\) is the zCDP budget assigned to the age release. The coefficient \(c_G\) can be calculated from public query operators, privacy sensitivity, and reconstruction. It does not require the private age counts.

If the DP reference release receives budget \(b_D\), the Blowfish age budget needed to match its expected average range error is

\[
\boxed{b_G=b_D\left(\frac{c_G}{c_D}\right)^2.}
\]

For the specific strategies and workload derived below, the retained age-budget fractions are approximately 30.67% for Adult and 37.80% for Diabetes. These percentages apply to the original age allocation, not to the total synthesis budget.

**This matches the average expected error of linear reconstructed range answers. It does not guarantee that every individual range improves, or that the final AIM model matches the baseline's actual error.** The DP reference here is the repository's direct age-histogram release with public-total adjustment, not the optimal DP range-query mechanism.

## 2. Intuition: count errors depend on noise, even without knowing the counts

Consider two age bins with private counts 100 and 200. Suppose their released counts are \(100+\eta_1\) and \(200+\eta_2\). The true range count is 300; its released value is \(300+\eta_1+\eta_2\). The error is therefore \(\eta_1+\eta_2\): the true counts cancel.

If the two noises are independent Gaussians with standard deviation 10 records, the range error has standard deviation

\[
\sqrt{10^2+10^2}=14.1421.
\]

For a zero-mean Gaussian variable \(Z\) with standard deviation \(s\),

\[
\mathbb E|Z|=\sqrt{2/\pi}\,s\approx0.797885s.
\]

Thus the expected absolute range error is about 11.28 records. This is an average over repeated noise draws, not the error guaranteed in a particular release. Reconstruction can introduce correlations; the covariance calculation below accounts for them.

## 3. Public operators and the declared workload

A query operator is a fixed recipe specifying which counts to combine. For four age bins, the row vector \(w=(1,1,1,0)\) asks for the sum of the first three counts. The recipe is public, although its answer is private.

| Symbol | Meaning | Public information used |
|---|---|---|
| \(x\in\mathbb R^k\) | Age histogram | Counts are private |
| \(N=\mathbf1^Tx\) | Total record count | Public under our bounded-neighbor setup |
| \(A_G\) | Strategy: which weighted counts are measured | Age-bin domain and chosen policy/strategy |
| \(B_G,d_G\) | Linear reconstruction and public-total correction | Strategy and known-total constraint |
| \(w_j\) | One original age-range query | Chosen contiguous bin interval |
| \(W\) | Matrix whose rows are the range queries | Public workload definition |
| \(\Delta_G(A_G)\) | L2 sensitivity across protected substitutions | Policy graph and strategy |
| \(b\) | Age measurement's zCDP budget | Public allocation |

Adult uses 17 age bins and 153 contiguous nonempty intervals. Diabetes uses 13 bins and 91 intervals. All intervals receive equal weight, including width-one intervals and the full-domain interval. The full-domain count has zero error because \(N\) is public. Width is measured in encoded bins; theta = 1 does not mean one year. This reproduces the existing range metric.

The calculation concerns one-dimensional age intervals. Two-dimensional rectangles and joint workloads require their own query operators and sensitivity/reconstruction calculations.

## 4. Derivation of expected range error

### 4.1 Gaussian release and reconstruction

Release

\[
y=A_Gx+\eta,\qquad
\eta\sim\mathcal N\!\left(0,\frac{\Delta_G(A_G)^2}{2b}I\right).
\]

The Gaussian scale follows the zCDP calibration used in AIM [1, 3]. Sensitivity is computed under the actual neighbor relation; our bounded direct histogram has sensitivity \(\sqrt2\), unlike the unbounded value 1.

Define the linear count estimate

\[
\widehat x=B_Gy+d_GN.
\]

For this estimate to be unbiased on every histogram with public total \(N\), require

\[
B_GA_G+d_G\mathbf1^T=I_k.
\]

Substitution gives \(\widehat x-x=B_G\eta\). Its covariance is

\[
\Sigma_G(b)=\frac{\Delta_G(A_G)^2}{2b}B_GB_G^T.
\]

The general reconstruction idea follows the matrix-mechanism and policy-transformation framework [2]; the following Gaussian expected-MAE derivation is specific to the estimator defined here.

### 4.2 Propagate noise to each range

For original range query \(w_j\), the reconstructed error is

\[
w_j(\widehat x-x)=w_jB_G\eta.
\]

Therefore,

\[
\operatorname{Var}\bigl(w_j(\widehat x-x)\bigr)
=\frac{\Delta_G(A_G)^2}{2b}\|w_jB_G\|_2^2,
\]

and its expected absolute error is

\[
\mathbb E\left|w_j\widehat x-w_jx\right|
=\frac{\Delta_G(A_G)}{\sqrt{\pi b}}\|w_jB_G\|_2.
\]

This includes both sensitivity and noise amplification by reconstruction. Sensitivity alone cannot determine the saving.

### 4.3 Average over the range workload

For \(K\) equally weighted range queries,

\[
c_G=\frac{\Delta_G(A_G)}{K\sqrt\pi}
\sum_{j=1}^K\|w_jB_G\|_2.
\]

Then \(\mathbb E[\operatorname{RangeMAE}(b)]=c_G/\sqrt b\). The range errors need not be independent: expectation of the average equals the average of expectations. Correlation matters for uncertainty about the realized MAE, but does not invalidate this expected-value calculation.

Equivalently, write \(\Sigma_G(b)=S_G/b\). The coefficient is

\[
c_G=\frac{\sqrt{2/\pi}}{K}\sum_{j=1}^K
\sqrt{w_jS_Gw_j^T}.
\]

Everything in \(c_G\) is public under the stated setup.

## 5. Convert expected error into required budget

The standard-DP reference has expected error \(c_D/\sqrt{b_D}\). Equating it to the Blowfish value gives

\[
\frac{c_G}{\sqrt{b_G}}=\frac{c_D}{\sqrt{b_D}}
\quad\Longrightarrow\quad
b_G=b_D(c_G/c_D)^2.
\]

If \(c_G<c_D\), the transferable amount is \(\delta=b_D-b_G\). If \(c_G\ge c_D\), this specific strategy yields no saving; retaining a DP-valid strategy remains an option under the weaker graph policy. Cases with a zero reference coefficient need separate handling and are not divided by zero.

Alternatively, for a public expected-MAE target \(\tau>0\), choose

\[
b_G\ge(c_G/\tau)^2.
\]

For example, halving expected error at equal budget means retaining one quarter of the original budget to match the reference error. This is an algebraic allocation rule, not a search over private realized errors.

## 6. Specialization to our theta = 1 age strategy

This section fixes the operators needed to reproduce the numerical estimates. Both estimators use the same public total \(N\), and neither enforces nonnegative counts in this linear calculation.

### 6.1 Direct DP age-histogram reference

Measure \(A_D=I_k\) with bounded sensitivity \(\sqrt2\). Each raw coordinate has Gaussian noise variance \(1/b_D\).

Use the public-total projection

\[
H=I_k-\mathbf1\mathbf1^T/k,\qquad
\widehat x_D=Hy+(N/k)\mathbf1.
\]

Thus \(B_D=H\), and \(\Sigma_D(b_D)=H/b_D\). For a range spanning \(\ell\) bins,

\[
\operatorname{Var}(w\widehat x_D-wx)
=\frac{\ell(k-\ell)}{kb_D}.
\]

The full-domain range has \(\ell=k\) and variance zero. Omitting this known-total projection would produce a different reference and different budget ratios.

### 6.2 Blowfish path strategy

Let \(E\) be the signed incidence matrix of the age path: each column has +1 at one bin and -1 at its adjacent bin. Let \(e_0\) denote the first unit vector, and define the same grounded strategy construction used by the repository:

\[
P=[E\mid e_0],\qquad
Q=P^T(PP^T)^{-1},\qquad A_G=Q.
\]

For a path, \(QE\) consists of an identity matrix on edge coordinates and a zero anchor row. Therefore the exact protected-edge L2 sensitivity is 1.

The release includes noisy edge coordinates and a noisy anchor coordinate. Because the total \(N\) is already public, reconstruct using

\[
B_G=[E\mid0],\qquad d_G=e_0,\qquad
\widehat x_G=E y_{\rm edges}+e_0N.
\]

This discards only the redundant noisy total coordinate. It does not insert any exact private age-bin or age-group totals. The reconstruction identity in Section 4 holds, and

\[
\Sigma_G(b_G)=\frac{EE^T}{2b_G}.
\]

Let \(t(w)\) be the number of path edges crossing the boundary of the interval: 0 for the full domain, 1 for a proper interval touching a domain endpoint, and 2 for a strictly interior interval. Then

\[
\operatorname{Var}(w\widehat x_G-wx)=\frac{t(w)}{2b_G}.
\]

Consequently, the public coefficients are

\[
c_D=\frac1K\sum_w\sqrt{\frac{2\ell(w)(k-\ell(w))}{\pi k}},
\qquad
c_G=\frac1K\sum_w\sqrt{\frac{t(w)}\pi}.
\]

These formulas depend on the public number of bins and workload, not the empirical age distribution or chronological width of each bin.

## 7. Numerical predictions for Adult and Diabetes

| Dataset | Bins | Ranges | c_DP | c_Blowfish | Retain age budget | Save age budget |
|---|---:|---:|---:|---:|---:|---:|
| Adult | 17 | 153 | 1.343133885 | 0.743792248 | 30.67% | 69.33% |
| Diabetes | 13 | 91 | 1.183203524 | 0.727482758 | 37.80% | 62.20% |


Coefficients are in record-error units at age budget \(b=1\); for any other budget divide by \(\sqrt b\). These are analytical expectations, not fitted-model results from the earlier experiments.

### 7.1 Transfer specifically to income

Let \(b_I\) be the original income budget. Set

\[
b_I'=b_I+(b_D-b_G).
\]

For an unchanged income strategy and reconstruction, Gaussian measurement noise standard deviation changes by

\[
\frac{s_I'}{s_I}=\sqrt{\frac{b_I}{b_I'}}.
\]

Our current warm start divides 30% of the total budget equally among attributes. Adult has 14 attributes and Diabetes has 22, so initially age and income receive equal budgets. The resulting proposed allocations are:

| Dataset | Original age | Proposed age | Transfer | Original income | Proposed income |
|---|---:|---:|---:|---:|---:|
| Adult | 2.1429% | 0.6571% | 1.4857% | 2.1429% | 3.6286% |
| Diabetes | 1.3636% | 0.5155% | 0.8481% | 1.3636% | 2.2118% |


All allocations in the table are percentages of the total synthesis budget. The remaining one-way budgets, 10% selection allocation, and 60% iterative measurement allocation stay unchanged. Moving the age saving to income leaves the total warm-start allocation at 30% and the overall budget unchanged.

The predicted direct income-noise reductions are 23.15% on Adult and 21.48% on Diabetes. They are not established reductions in the final income histogram error. Direct cell noise, public-total projection, nonnegative fitting and later measurements must not be conflated.

A selected three-way query could receive the saving instead, but the effect depends on its original allocation. More precise joint measurements do not by themselves guarantee lower average error across all three-way tables.

## 8. Average accuracy is different from matching every range

The retained fractions above match one metric: uniform average expected absolute range error. Some individual ranges can become less accurate.

To match every nonconstant range individually, the required budget is

\[
b_G\ge b_D\max_{j:c_{D,j}>0}
\left(\frac{c_{G,j}}{c_{D,j}}\right)^2,
\]

where \(c_{G,j}\) is the coefficient for one query rather than the workload average. A zero-error reference query must also have zero candidate error; otherwise no finite match is possible for that query.

For these path and direct-DP strategies, an interior single-bin range has variances \(1/b_G\) and \((k-1)/(kb_D)\), respectively. The maximum required fraction is \(k/(k-1)\):

- Adult: 106.25% of the original age budget.
- Diabetes: 108.33% of the original age budget.

Thus **there is no budget saving for a requirement that every range match or beat its DP counterpart under these specific strategies**. This does not rule out a different strategy; it limits this calculation. Fine age-bin accuracy is not preserved by the average-range allocation rule.

Matching a maximum-error metric, an average squared-error metric, or a high-probability tolerance also requires its own coefficient or bound. The MAE allocation ratios should not be reused unchanged for those objectives.

## 9. What this does and does not establish for AIM

The calculation establishes the required budget for fixed unbiased linear estimates. The current private mechanism uses these measurements inside a nonlinear, nonnegative graphical-model fit and then performs adaptive rounds. The linear error formula is not a closed-form expression for that final model's error.

In particular:

- Nonnegative fitting can introduce bias and change the error distribution.
- Other age-containing observations can improve or alter age-range answers.
- Changed initial measurements can change later selections and model structure.
- Income may already receive information through later joint measurements.
- Conditioning on a realized adaptive measurement schedule does not generally justify treating all earlier noises as independent, centered draws under that conditioning.
- The DP reference here is a fixed age release, not the realized final range accuracy of a standard-DP AIM execution.

AIM already develops a posteriori error bounds using private outputs [1, Section 5]. A suitable route for this proposal is to account for the actual transformed-noise covariance and check, for each original range,

\[
|w\widehat x_{\rm fit}-wx|
\le |w\widehat x_{\rm fit}-\widetilde q_w|
   +|\widetilde q_w-wx|,
\]

where \(\widetilde q_w\) is its linear noisy estimate. The first term is observable from private outputs. For the fixed release considered here, the second has a known Gaussian distribution. For example, a union bound with Gaussian quantiles can bound all K noise terms simultaneously without assuming independent ranges.

This is an accuracy-audit principle, not an implemented guarantee for the transformed AIM pipeline. Matching a fixed absolute accuracy bound is also different from knowing or matching another private run's realized error. Any generation safeguard or adaptive stopping rule needs its own derivation and accounting.

## 10. Proposed allocation procedure

1. Declare public age bins, policy, range workload and query weights. Specify whether the target is expected average MAE, individual-query precision, or a probability bound.
2. Specify the DP reference strategy, known-total treatment and age budget. Calculate the corresponding coefficient; do not substitute the observed final AIM error ratio.
3. Construct the Blowfish measurement and unbiased reconstruction operators. Check exact protected-edge sensitivity and the reconstruction identity.
4. Calculate the covariance-derived coefficient and retained fraction. If there is no saving, retain the DP-compatible measurement or report the unmet allocation goal.
5. Allocate the saving to a publicly declared target such as income. Make the decision before accessing private measurements.
6. Update per-attribute noise scales and pass the correct observation standard deviations to fitting. The existing warm start has one common per-attribute budget, so this would require an explicit implementation change.
7. Track initialization, selection and all measurements in the same zCDP ledger. Conservatively summing their costs under the declared graph remains valid. A DP income release is also valid under that graph. Already-spent budget cannot be refunded [3].
8. Before making a final-accuracy claim, validate the fitted-model range and target-histogram errors and derive an appropriate output-based accuracy bound. Private true-error measurements used for calibration are not free deployable decisions.

No allocation changes or new synthesis runs are implemented by this report or its calculator. The public calculation itself spends no privacy budget.

## 11. Verification and reproduction

The accompanying NumPy calculator reads no private data, no saved private histograms, and no experiment-result files. It uses only the declared public dimensions: Adult (17 age bins, 14 attributes) and Diabetes (13, 22).

The checked identities include unbiased public-total reconstruction, exact path/complete-graph sensitivities, agreement between matrix covariances and closed-form range variances, expected average-error matching after rescaling, and the stronger every-range requirement. An additional 20,000 independent noise-only draws per estimator check the analytical expectations. Within a draw, range queries are correlated; the Monte Carlo standard error is computed across draws, not across range queries.

| Dataset | Estimator and budget | Analytical expected MAE | Monte Carlo mean | Monte Carlo SE |
|---|---|---:|---:|---:|
| Adult | DP, b = 1 | 1.343134 | 1.344708 | 0.003005 |
| Adult | Blowfish, b = 0.306665 | 1.343134 | 1.340129 | 0.001756 |
| Diabetes | DP, b = 1 | 1.183204 | 1.180563 | 0.002697 |
| Diabetes | Blowfish, b = 0.378030 | 1.183204 | 1.184720 | 0.001795 |


These Monte Carlo values verify noise propagation only. They do not provide evidence about private-data utility or final AIM behavior. All discrepancies are within six Monte Carlo standard errors of the analytical value.

From the repository root, reproduce the calculation with:

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe docs/research/age_range_budget_estimator.py --output docs/research/age_range_budget_estimates_2026-10-26.json
```

Use `--draws 0` to run the deterministic calculations without Monte Carlo. The JSON records NumPy/Python versions, calculator SHA-256, exact numerical values, and validation outcomes. No JAX cache or model fit is required.

### Project evidence and artifacts

- [Public calculator](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/docs/research/age_range_budget_estimator.py).
- [Numerical estimates and checks](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/docs/research/age_range_budget_estimates_2026-10-26.json).
- [Policy measurement construction](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/experiment/mechanism/policy.py).
- [Current budget allocation and measurement loop](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/experiment/mechanism/optimized_aim.py).
- [Public age-bin encoding and warm-start settings](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/experiment/studies/archive/age_partition_graph_only/run.py).
- [Declared threshold-study workload](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/experiment/studies/archive/age_threshold_graph_only/PROTOCOL.md).
- [Range metric implementation](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/experiment/studies/archive/age_threshold_graph_only/evaluation.py).

## 12. Sources and attribution

1. McKenna, R., Mullins, B., Sheldon, D., and Miklau, G. (2022). *AIM: An Adaptive and Iterative Mechanism for Differentially Private Synthetic Data*. PVLDB 15(11), 2599-2612. [Paper](https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf), [DOI](https://doi.org/10.14778/3551793.3551817). Sections 2, 4 and 5 support Gaussian accounting, adaptive synthesis and output-based uncertainty analysis. The report's allocation rule is not claimed as an existing AIM feature.
2. Haney, S., Machanavajjhala, A., and Ding, B. (2015). *Design of Policy-Aware Differentially Private Algorithms*. PVLDB 9(4), 264-275. [Published paper](https://www.vldb.org/pvldb/vol9/p264-haney.pdf), [full version](https://arxiv.org/html/1404.3722). Sections 4 and 5 provide policy-aware linear transformations and range strategies. Their stated Laplace/pure-DP bounds should not be substituted directly for the Gaussian/zCDP calculations in this report.
3. Bun, M., and Steinke, T. (2016). *Concentrated Differential Privacy: Simplifications, Extensions, and Lower Bounds*. [Paper](https://arxiv.org/abs/1605.02065). Supports Gaussian zCDP calibration and composition.
4. Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [DOI](https://doi.org/10.48550/arXiv.2609.00065). Acknowledged for the scientific-critical-thinking and literature-review procedural guidance used to structure this report; it does not supply or validate the mathematical result.

Source check: 26 October 2026. This is a methods report with targeted verification of the three named primary works and the procedural reference, not a systematic literature review or a claim of novelty. The named arXiv/publisher pages and the project files above were inspected; no broad literature-search queries were issued for this report. The numerical estimates were recomputed from the displayed operators rather than taken from a source paper or the earlier fitted-model plots.
