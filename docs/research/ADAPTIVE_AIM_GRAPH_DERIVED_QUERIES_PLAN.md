# Adaptive AIM with graph-derived queries

**Status.** Design handoff for implementation and execution after review.

## 1. Objective and scope

Give adaptive AIM a choice between a complete marginal and a single weighted
count derived from the Blowfish policy graph. Evaluate both choices by their
expected reduction in error on the **same original three-way marginal workload**
per unit of privacy budget. When the policy makes a query cheaper, keep the
savings in AIM's global ledger so later rounds can use them.

The pilot uses Adult, bounded adjacency, and the 17-bin age encoding from the
previous threshold study. Start at age \(\theta=4\), measured in **encoded
bins**, and accept a configurable integer \(\theta\) from 1 to 16. Treat the
encoded schema, category vocabularies, and row count as public and fixed across
runs. For a future private input, freeze the category schema independently of
the records before constructing the bank. The existing Adult encoder can infer
categorical levels from its input.

The Blowfish policy is the repository's Cartesian product graph. One protected
change alters one attribute, using the age threshold on age and a complete
graph on every other attribute. The standard DP comparator permits replacement
of an entire record, including simultaneous changes to several attributes.
Equal numerical \(\rho\) yields comparable accounting under these two stated
adjacencies. [Policy matrix implementation](../../experiment/mechanism/policy.py)

## 2. Derive queries from the graph matrix

Let \(x_C\) be the count vector on a candidate scope \(C\), in the repository's
named-clique order and C-order cell layout. Take \(B_C\) from
**policy.incidence(shape, radii)**. Its edge column \(b_e=e_u-e_v\) represents a
protected replacement between projected cells \(u\) and \(v\). Query
construction uses these two nonzero entries as an undirected edge. Exclude the
anchor column that the existing grounded inverse uses. The derivation needs
the sparse incidence and graph distances only.

### Scalar construction

For two distinct vertices \(a,b\) in the same connected component, run
breadth-first search from \(a\), then define

$$
q(v)=\min\!\left(1,\frac{d(a,v)}{d(a,b)}\right),\qquad
Q(x_C)=q^\top x_C.
$$

The query counts records with weights between zero and one. The weights at
\(a\) and \(b\) are zero and one, respectively. Along an edge, \(d(a,v)\) can
change by at most one, giving sensitivity at most \(1/d(a,b)\). Along a shortest
path from \(a\) to \(b\), a total change of one over \(d(a,b)\) steps requires at
least one edge change of \(1/d(a,b)\) or more. The formula therefore minimizes
worst-case sensitivity for that pair. Choosing a diameter pair minimizes it
over all unit-span scalar queries on a connected graph. The graph determines
this cost bound. AIM estimates how useful the resulting query is.

On a disconnected graph, run this construction inside a component and extend
the weights by a constant on every other component. The component indicators
span the zero-sensitivity queries because \(B_C^\top q=0\) exactly when the
weights are constant on each component. Under bounded adjacency, these totals
are invariants. The connected Adult threshold pilot has only the overall total
as an invariant. Keep the public total in the existing PGM constraint and
leave disconnected-policy support outside this first implementation.

### Candidate bank for the pilot

1. Keep direct histograms on the existing one- and two-way scopes, plus eligible
   three-way scopes with at most 256 cells. A direct histogram has \(A=I\).
2. On age alone, take sources at the first, middle, and last bin. For each
   source, choose a farthest reachable bin, breaking ties by encoded bin order.
   Use the distance formula for those three source–target pairs. This includes
   a diameter pair for the threshold graph. Generate the bank once from the
   configured graph before any private selection.
3. On age × income, add the same age profiles multiplied by each public income
   category indicator. These queries return weighted counts for individual
   income groups. Price every query on the full age × income graph. An income
   edge can change an indicator from zero to one at a fixed age, so this
   construction can have sensitivity 1 even when the age-only profile costs
   less. Keep these as candidates and let the common score determine their use.
4. Canonicalize named scope order. Drop constants and deduplicate within a scope
   using the centered scalar row, up to sign, so equivalent queries do not get
   extra chances in the exponential mechanism. Keep a deterministic
   representative and price its actual row. Assign a stable ID to each query
   using the scope and a public construction identifier. Record the exact bank
   and its version in the run metadata.

For \(\theta=4\), the distance profile from bin 0 gives weight 0 at bin 0, then
weights \(1/4,1/2,3/4,1\) on bins 1–4, 5–8, 9–12, and 13–16, respectively.
The diameter is 4. At \(\theta=7\) the same construction gives three steps and
sensitivity \(1/3\). The pilot bank is deliberately small. Additional shapes
or stacked measurements can use the same pricing interface.

### Exact sensitivity and price

For a scalar use \(A=q^\top\). For a general matrix-valued query \(A\), use the
maximum Euclidean norm of its response to any allowed replacement:

$$
\Delta_{\mathrm{BF}}(A)=\max_e\|(AB_C)_{:e}\|_2,\qquad
\Delta_{\mathrm{DP}}(A)=\max_{u,v}\|A_{:u}-A_{:v}\|_2.
$$

Thus a scalar uses max absolute edge change for Blowfish and max weight minus
min weight for standard DP. A multi-cell direct histogram has sensitivity
\(\sqrt{2}\) in both pilot arms. A future stacked release must use its joint
sensitivity, with edge changes measured across the whole vector.

With independent Gaussian noise of standard deviation \(\sigma_A\) per
coordinate, the measurement costs
\(\rho_{\rm meas}(A)=\Delta(A)^2/(2\sigma_A^2)\). Compare savings for the
**same query and noise**, using the appropriate arm's adjacency.
For the \(\theta=4\) age-only example, sensitivities \(1/4\) and \(1\) give a
Blowfish/DP cost ratio of \(1/16\). This prices that weighted count and says
nothing by itself about the accuracy of reconstructed cells. Use exact edge
differences and conservatively round positive sensitivity bounds for accounting.
[Blowfish policy-aware linear queries](https://www.vldb.org/pvldb/vol9/p264-haney.pdf),
[Gaussian and concentrated privacy accounting](https://arxiv.org/abs/1605.02065)

## 3. Score candidates on a common workload

The current transformed selector compares absolute discrepancies in each
candidate's coordinates, subtracts expected noise, and applies an
attribute-occurrence weight. Replace that rule in the new arm with a
one-step estimate of the improvement to the original three-way cell counts.
Keep the existing selector available to historical studies.
[Current transformed selector](../../experiment/mechanism/transformed_adaptive_aim.py)

Let \(\mathcal W\) be all 364 original Adult three-way tables, including tables
ineligible as candidates under the 256-cell cap. Give each table equal weight.
Use \(L(x,\hat x)=\sum_{T\in\mathcal W}\|x_T-\hat x_T\|_1/(N|\mathcal W|)\),
which is the existing normalized table L1 metric. The score uses this loss
directly, so it does not multiply by the old attribute-occurrence weight.

1. Condition on the prior private transcript and current fitted model. Write
   the simulated noisy innovation as
   \(z=A(x_C-\hat x_C)+\eta,\ \eta\sim\mathcal N(0,\sigma_A^2 I)\).
2. Calculate a zero-sum correction in count space. With
   \(H_C=I-\mathbf 1\mathbf 1^\top/|C_{\rm cells}|\), use
   \(D_A=(A H_C)^+\) and \(\delta_C=D_A z\). For direct histograms use the
   subtract-the-mean operation without forming a dense identity. For a scalar
   \(q\), multiply \(z\) by
   \((q-\bar q\mathbf 1)/\|q-\bar q\mathbf 1\|_2^2\).
3. For each target table \(T\supseteq C\), spread \(\delta_C(c)\) over the
   remaining cells using the current fitted model's conditional probabilities
   \(\widehat p(T\setminus C\mid C=c)\). Use a deterministic uniform conditional
   on a zero-mass slice. Call this linear lift \(J_{T,C}\). When \(T=C\), the
   lift is the identity. The proxy assigns zero gain to other tables, so they
   cancel in the score. Keep the proxy linear even if a predicted cell becomes
   negative. Private-PGM supplies the actual constrained fit after selection.
4. Estimate the post-measurement error using the analytic mean absolute value
   of a normal variable per target cell, with mean
   \(x_T-\hat x_T-J_{T,C}D_A A(x_C-\hat x_C)\) and standard deviation given
   by \(\sigma_A\) times the row norm of \(J_{T,C}D_A\). For a cell with
   residual mean \(\mu\) and standard deviation \(\tau>0\), use
   \(\tau\sqrt{2/\pi}\exp(-\mu^2/(2\tau^2))+
   |\mu|(2\Phi(|\mu|/\tau)-1)\), where \(\Phi\) is the standard normal CDF.
   For \(\tau=0\) use \(|\mu|\). Sum with the same workload weights.
   Each row of the lift is a conditional probability times one row of
   \(D_A\), so compute the row norms without materializing the lift matrix.
   Keep negative predicted gains in the score.

$$
G_A=L(x,\hat x)-\mathbb E_\eta[L(x,\hat x_{\rm lookahead}(A,\eta))],\qquad
s_A=\frac{G_A}{\rho_{\rm select}+\rho_{\rm meas}(A)}.
$$

The denominator is the cost of the whole round if AIM selects \(A\). A small
measurement cost can help a query rank higher, while the estimated impact on
actual table errors makes a scalar and a full histogram comparable. The proxy
does not model all changes a PGM refit can make and does not guarantee an
improvement. Cache public row operators, the containing-table lists, and the
current round's model projections. Operate only on named scopes and targets.
[Current three-way metric](../../experiment/evaluation/metrics.py)

## 4. Select privately

Scores use true counts. Compute them only inside the selector and sample with
the exponential mechanism. Freeze the eligible set, fitted model, conditional
lifts, prices, and noise scales given the prior private transcript. Feasibility
uses the public bank, remaining ledger, and model guard. Raw scores, exact
counts, and per-round realized true error stay out of mechanism logs.

The selection sensitivity must cover the **entire ratio**. For a single
allowed record change \(e\), let \(d_C(e)\) and \(d_T(e)\) be the changes in
the projected count vectors. They are zero or a signed difference of two cell
vectors. The score numerator changes by at most

$$
\frac{1}{N|\mathcal W|}
\sum_{T\supseteq C}\!
\left(\|d_T(e)\|_1+\|d_T(e)-J_{T,C}D_A A d_C(e)\|_1\right).
$$

This follows by applying the reverse triangle inequality to the old and new
losses, using the same Gaussian distribution on both neighboring inputs.
An efficient certified bound for the first implementation is
\(|\{T:T\supseteq C\}|\,(4+M_A)/(N|\mathcal W|)\), with
\(M_A=\max_e\|D_A A d_C(e)\|_1\). Each histogram change has L1 at most 2, and
the conditional lift is L1-nonexpansive. Compute \(M_A=2\) for a direct
multi-cell histogram. For a scalar row with centered vector \(q_c\), use
\(M_A=\|q_c\|_1\Delta(A)/\|q_c\|_2^2\). This bound avoids enumerating an Adult
joint domain and applies to both stated neighbor relations using their
respective \(\Delta(A)\).

Divide each bound by its round-cost denominator and take the maximum \(S\)
over the eligible bank. Sample with probabilities proportional to
\(\exp(\sqrt{8\rho_{\rm select}}\,s_A/(2S))\), subtracting the maximum score
for numerical stability. A zero bound permits uniform selection. The bound can
be loose, and the cheapest candidate may enlarge the common bound. Check this
in the pilot before attributing weak gains to the query bank. Keep
\(\rho_{\rm select}\) charged in the global ledger.
[Adaptive AIM and exponential selection](https://arxiv.org/abs/2201.12677)

## 5. Measure, fit, anneal, and spend the remainder

- **Warm start.** Measure the same direct one-way histograms at the same nominal
  budgets in every arm. Reuse the existing warm-start horizon, 90/10 nominal
  measure/selection split, and 32 MiB model guard settings.
- **Ordinary adaptive round.** Given nominal measurement budget \(b\), use
  \(\sigma=1/\sqrt b\) in every candidate's measurement coordinates. This
  reproduces the nominal budget \(b\) for a direct histogram. A unit-span
  scalar costs \(b/2\) in the DP arm, and the \(\theta=4\) age profile
  costs \(b/32\) in Blowfish. Compare actual charges with the **same-query DP
  price** at that noise level when reporting policy savings. Limit feasibility
  by actual proposed spend and the existing model-size rule before selection.
- **Measurement and fit.** Release only the selected \(Ax_C+\eta\) at its
  allocated \(\sigma\). Fit that operator and noisy vector on its original
  named scope with a Private-PGM **LinearMeasurement** and the true
  measurement standard deviation. Private-PGM keeps a model over the original
  attributes. It matches each measured linear answer against the same operator
  applied to the model's marginal.
- **Repeated queries.** Use a query-keyed measurement collection with an
  explicit scope on each entry. Pool independent repeats of the **same
  operator** by inverse variance, using existing **merge** logic. Two
  different operators on the same scope remain separate PGM inputs. The model
  guard uses unique scopes. Add a compatible PGM entry point or adapter that
  preserves callers using the current clique-keyed fit.
- **Annealing.** After the private refit, compare the change in the selected
  query's fitted answers to its expected Gaussian L1 noise,
  \(m\sigma\sqrt{2/\pi}\) for \(m\) measured coordinates. On a nonterminal
  round, multiply nominal selection and measurement costs by four when
  model change is at or below this threshold. Use the existing final fit
  multiplier and 1,000 iterations for ordinary fits.
- **Budget ledger and terminal round.** Debit only the actual SELECT and
  MEASURE charges. Saved budget stays in the remaining pool and can fund
  additional rounds. Use the existing terminal trigger when there is
  insufficient budget for two nominal rounds. In the terminal round,
  allocate the remainder using the existing 90/10 split for every candidate
  and set \(\sigma_A=\Delta(A)/\sqrt{2\rho_{\rm meas}}\) before scoring.
  This converts policy advantages into terminal precision and spends the
  remainder within numerical tolerance. Track terminal precision separately
  from spend savings in ordinary rounds.

[Adaptive schedule and repeat pooling](../../experiment/mechanism/adaptive_aim.py),
[Private-PGM integration](../../experiment/mechanism/pgm.py)

## 6. Adult evaluation

The pilot uses \(\rho=0.01\), with five paired algorithm seeds (10–14), on one
fixed Adult table. Run a one-seed smoke test first. After the pilot and ledger
checks, extend the same configuration to \(\rho=0.0025\) and \(0.04\).

| Arm | Candidate bank | Accounting |
| --- | --- | --- |
| Standard DP, mixed | Direct marginals and the same public graph-derived queries | Bounded whole-record DP |
| Blowfish, mixed | Identical mixed bank | Age threshold policy |
| Blowfish, marginals only | Direct marginals | Same age threshold policy |

The first two arms share the scoring rule, query operators, and adaptive
schedule. Their comparison captures the effect of using the policy in
selection and measurement. The last two arms isolate the effect of adding the
graph-derived bank within Blowfish. The existing standard AIM experiment
provides historical context for its original selector.

- **Primary outcome.** Mean normalized cell L1 on the original 364 three-way
  tables of the completed PGM fit. Secondary slices use the same definition
  over the 78 age-containing tables and the 286 age-free tables. The workload
  is fixed across arms and \(\theta\) values.
- **Budget outcomes.** Report ordinary-round same-query DP reference charges,
  actual SELECT and MEASURE spend, policy savings, number of adaptive rounds,
  measurement types, repeats, anneals, and terminal noise. Check whether the
  new arm actually makes more measurements over each seed pair. A lower
  price alone does not establish that one specific later selection came from
  that saving.
- **Diagnostics.** Retain selected IDs, public sensitivities, noise scales,
  common selection bounds, and costs. Diagnose lookahead gain versus actual
  refit improvement on toy/public Adult study data only, outside production
  mechanism logs. Fit quality on the full model remains the outcome.
- **Reporting.** Save seed-level results plus paired absolute and relative
  differences with uncertainty across seeds. Plot one mean line per arm over
  \(\rho\), with separate all-table, age, and age-free panels. Treat five seeds
  on one dataset as exploratory mechanism variability. Record the public
  bank, policy, encoding, dataset and source hashes, seeds, settings, elapsed
  time, and peak memory in resumable study outputs.

[Earlier Adult \(\theta=4\) study and saved grid](../../experiment/studies/archive/age_adaptive_transformed_theta4/README.md)

## 7. Implementation order and verification

1. Add public query construction and exact sensitivity checks under
   **experiment/mechanism/**. Check a four-node path, disconnected
   component indicators, and the Adult age profiles at \(\theta=1,4,7,16\).
   Exhaustively test edge bounds on small scopes, including a non-age edge
   in an age × income query and simultaneous substitutions under standard DP.
2. Add the lookahead and calibrated SELECT. Check a hand-computable scalar
   and identity case, the zero-sum correction, and analytic expected L1
   against Gaussian simulation on a toy table. Exhaustively check observed
   score changes against the claimed bound on a tiny domain under both
   adjacencies, including candidates with different prices.
3. Integrate the adaptive driver and PGM adapter. Check two operators on one
   scope, repeat pooling, original fit callers, and exact accountant
   recomputation through warm start, discounted rounds, annealing, and the
   terminal round. Use a deterministic or scripted toy case to verify that
   reducing a round charge can fund another measurement.
4. Add a separate study under
   **experiment/studies/archive/age_adaptive_graph_queries/**. Keep evaluation imports
   in the study and reuse the existing Adult loader, projection cache, and
   result checkpoint conventions. Preserve the old studies and their saved
   results. Begin with a single Windows worker and an isolated JAX cache
   using the repository's **.venv/Scripts/python.exe** interpreter. Give each
   concurrent process its own cache if the sweep later uses multiple workers.
5. Run repository policy, PGM, and AIM checks, then the single Adult smoke
   case. Verify the schema, bank, spend, finite metrics, absence of raw
   scores in traces, and workstation runtime/memory before the five-seed pilot.
   Proceed to the wider grid with the same specification. Record any changes
   made after seeing pilot results before comparing the expanded runs.

The experimental-design and scientific-critical-thinking skills informed the
paired comparison and verification plan. [Kassis et al., Scientific Agent Skills (2026)](https://arxiv.org/abs/2609.00065)
