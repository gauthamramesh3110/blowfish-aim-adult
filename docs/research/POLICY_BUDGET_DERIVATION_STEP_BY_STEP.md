# Policy DP Budget: A Step-by-Step Derivation

## Goal

Fix Standard DP's age budget. Find the Policy DP budget that gives the **same expected average absolute error across the same age-range queries**. Any saving can then be allocated elsewhere.

We assume fixed measurement strategies, zero-mean Gaussian noise, and exact linear reconstruction. This derivation covers measurement and reconstruction, before AIM's final model fitting.

## 1. What budget are we talking about?

AIM accounts for privacy using an internal budget called \(\rho\). An overall \((\epsilon,\delta)\) requirement can be converted into a suitable \(\rho\). Below, **\(b\) is the part of \(\rho\) assigned to the age measurement**, not epsilon itself.

Our current experiments use 30% of total \(\rho\) for initial one-way measurements, divided equally among attributes; 10% for selection; and 60% for ten selected two-/three-way measurements. With \(d\) attributes, the initial age budget is \(b=0.30\rho/d\).

**Why:** We must identify which allocation we are reducing.

## 2. What is public, and what is private?

The age-bin counts are private. The rules specifying what to measure and how to combine measurements are public.

For example, with four age bins, the operator \((1,1,0,0)\) means "add the first two bin counts." Standard DP measures bin counts directly; our Policy DP strategy measures graph-dependent weighted combinations and reconstructs the original ranges.

**Why:** We can calculate how noise affects each range without knowing the private counts.

## 3. Budget and sensitivity determine measurement noise

Let:

- \(\Delta\): L2 sensitivity of the entire measured vector under the chosen privacy definition.
- \(b\): budget allocated to that vector release.
- \(\sigma\): standard deviation of the independent Gaussian noise added to each measured coordinate.

Gaussian zCDP accounting gives

\[
b=\frac{\Delta^2}{2\sigma^2}
\quad\Longrightarrow\quad
\sigma=\frac{\Delta}{\sqrt{2b}}.
\]

Double sensitivity means double noise standard deviation. Four times the budget means half the standard deviation.

## 4. Convert one noise's standard deviation into expected absolute error

For zero-mean Gaussian noise \(n\),

\[
\mathbb E|n|=\sqrt{\frac2\pi}\,\sigma\approx0.798\sigma.
\]

\(\mathbb E\) means an average over repeated noise draws; absolute value prevents positive and negative errors from canceling in the accuracy metric. The factor \(\sqrt{2/\pi}\) is an exact Gaussian identity.

Substituting Step 3:

\[
\mathbb E|n|=\frac{\Delta}{\sqrt{\pi b}}.
\]

**Why:** We want average absolute error, rather than standard deviation.

## 5. Find the noise in a reconstructed range

Suppose a range adds two independently noisy counts. Its error is

\[
e=(x_1+n_1+x_2+n_2)-(x_1+x_2)=n_1+n_2.
\]

The true counts \(x_1,x_2\) cancel. Combine the **signed noises first**, then take the absolute value. For example, noises +5 and -4 give range error +1, not 9.

More generally, for range \(j\),

\[
e_j=a_{j1}n_1+\cdots+a_{jm}n_m.
\]

The \(a_{ji}\) are public reconstruction weights; they may be positive, negative, or zero. They combine the original independent measurement noises, so correlations introduced by reconstruction are included through these weights.

## 6. Calculate the range error's standard deviation

Independent noises, each with variance \(\sigma^2\), give

\[
\operatorname{Var}(e_j)=\sigma^2\sum_{i=1}^m a_{ji}^2.
\]

Define the reconstruction factor **now**, before using it:

\[
r_j=\sqrt{\sum_{i=1}^m a_{ji}^2}.
\]

Therefore the range error has standard deviation \(s_j=\sigma r_j\). Adding two independent noises gives \(r_j=\sqrt2\).

Equivalently, \(\operatorname{Var}(e_j)=v_j/b\), where \(v_j=\Delta^2r_j^2/2\). The symbol \(v_j\) is just shorthand for a known constant, not another budget.

**Why:** The measurement's noise standard deviation and the range error's standard deviation can differ.

## 7. Calculate expected absolute error for each range

The range error is also zero-mean Gaussian. Apply Step 4 to its standard deviation:

\[
\mathbb E|e_j|
=\sqrt{\frac2\pi}\,s_j
=\sqrt{\frac2\pi}\,\sigma r_j
=\frac{\Delta r_j}{\sqrt{\pi b}}.
\]

For example, if each of two independent measurement noises has \(\sigma=10\), their sum has standard deviation \(10\sqrt2\). Its expected absolute error is **11.28**, while each individual noise's expected absolute value is 7.98. We do not add 7.98 + 7.98.

## 8. Average across all range queries

Let \(K\) be the number of evaluated ranges. By definition,

\[
\operatorname{MAE}=\frac1K\sum_{j=1}^K|e_j|.
\]

Taking expectations and substituting Step 7:

\[
\mathbb E[\operatorname{MAE}]
=\frac1K\sum_{j=1}^K\mathbb E|e_j|
=\frac{\Delta}{\sqrt{\pi b}}\left(\frac1K\sum_{j=1}^K r_j\right).
\]

Define \(R=(1/K)\sum_j r_j\), the **average reconstruction factor**. Then

\[
\boxed{\mathbb E[\operatorname{MAE}]=\frac{\Delta R}{\sqrt{\pi b}}.}
\]

This averages errors of range queries, not noises of individual age bins. Independence between different range errors is not required for this averaging step.

The earlier notation \(c_G/\sqrt b\) means exactly the same thing: \(c_G=\Delta R/\sqrt\pi\).

## 9. Equalize Standard DP and Policy DP errors

Let \(b\) be Standard DP's age budget and \(b_P\) the required Policy DP age budget. Subscripts \(D\) and \(P\) identify their sensitivities and average reconstruction factors.

To match expected range MAE, set

\[
\frac{\Delta_P R_P}{\sqrt{\pi b_P}}
=\frac{\Delta_D R_D}{\sqrt{\pi b}}.
\]

Rearrange and square:

\[
\sqrt{\frac{b_P}{b}}=\frac{\Delta_P R_P}{\Delta_D R_D}
\quad\Longrightarrow\quad
\boxed{b_P=b\left(\frac{\Delta_P R_P}{\Delta_D R_D}\right)^2.}
\]

**The sensitivities do not cancel.** Only common constants cancel; both methods' sensitivity and reconstruction remain in the ratio.

## 10. Express the same rule using expected errors

Calculate both expected MAEs at the **same reference budget \(b\)**:

\[
E_D=\frac{\Delta_D R_D}{\sqrt{\pi b}},
\qquad
E_P=\frac{\Delta_P R_P}{\sqrt{\pi b}}.
\]

Their ratio already contains the sensitivity and reconstruction differences. Therefore,

\[
\boxed{b_P=b\left(\frac{E_P}{E_D}\right)^2.}
\]

Example: if \(E_D=10\) and \(E_P=5\), then \(b_P=b/4\). Policy DP's error at that reduced budget is \(5\sqrt{b/(b/4)}=10\), matching DP. Halving the error at equal budget permits four times less budget; this explains the square.

The saving is \(b-b_P\). If the ratio is at least 1, this strategy offers no saving. Assume a positive reference error; zero-error queries need separate treatment.

## What this result promises

It matches **average expected range MAE under fixed linear reconstruction**, not every individual range or the final AIM model's realized error. Any public-total correction must be included in the reconstruction weights. Reducing age's budget changes its noise, so final fitting and target-attribute accuracy still require validation.

## References

- [AIM](https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf): Gaussian accounting, allocation, and fitted-model uncertainty.
- [Haney et al.](https://arxiv.org/html/1404.3722): policy-aware measurement and reconstruction.
- [Detailed project report](C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult/docs/research/AGE_RANGE_BUDGET_ESTIMATION_2026-10-26.md): full assumptions, public calculator and numerical estimates.

Procedural guidance: scientific-critical-thinking skill; [Kassis et al., Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065), acknowledged for structure and assumptions review.
