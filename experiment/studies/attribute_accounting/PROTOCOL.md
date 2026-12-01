# Attribute accounting in the baseline AIM mechanism

Prospective local protocol, 2026-12-01. This is not an external preregistration.
Configuration: config.json. Base: 48f304e3efcf0f77eb4266b1e43e0957420ede1b.
Freeze this protocol/configuration before new pilot outcomes. Changes required
for correctness must be recorded as deviations; pilot outcomes cannot be used
to tune confirmation settings or change the primary endpoint.

## One question

Does replacing scalar composition with per-attribute composition improve the
baseline synthesizer's accuracy under exactly the same bounded product policy
and rho cap, by allowing more measurements at unchanged per-round precision?

Problem: a scalar sum charges measurements of disjoint attribute sets together,
although a protected neighbor changes only one field of one record. A tighter
accountant can certify a longer sequence. Capacity is not an accuracy result.

## What stays fixed

Use the baseline encoding and policy_comparison policies unchanged on Adult
and BRFSS Diabetes. Adult has six threshold attributes, not an age-only policy;
theta is in encoded bins. Categorical axes have complete graphs. Their
Cartesian product permits one coordinate substitution per protected edge.
This is weaker than bounded whole-record DP even when all factors are complete.
There is no person-membership guarantee and no unbounded arm.

Fixed public encoded domain and public total are assumptions of the mechanism.
The existing encoder discovers categorical codes from these public benchmark
CSVs. A deployment must provide a public schema or privately discover it;
this study does not certify that preprocessing as private. Public benchmark
seeds support reproduction; deployment requires undisclosed secure randomness.

Do not change the Haney operators, sensitivities, quality score, candidate order,
Private-PGM likelihood, fit iterations, or nominal 10/45/45 budget split. Warm
start uses every one-way marginal. Candidate bank is every two-way marginal.
No graph-query additions, range-score changes, smoothness priors, model guards,
or archived adaptive-AIM scheduling are imported. This is the fixed-round
baseline from this repository, not a reproduction of full upstream AIM.

## Arms and accounting

Scalar control: reproduce aim.run(... relation='bounded', measurement='policy',
rounds=10). The filtered implementation must reproduce its selected sequence
and fitted marginals in parity checks before real-data comparisons.

Attribute treatment: identical public noise levels and RNG seed. Continue
rounds while their joint SELECT-plus-MEASURE charge is feasible. Before private
selection, remove pairs whose measurement would exceed either endpoint's cap,
after reserving that selection's charge for every attribute. If no pair is
affordable, stop without evaluating private candidate scores. Selection remains
charged to every attribute, even when the winning pair contains only two.
No partial terminal release and no uncharged selection or true-score telemetry.

Let d be the number of attributes and T=10 the baseline number of rounds:

    warm cost per one-way = rho/(10d)
    selection cost per round = 9rho/(20T)
    measurement cost per round = 9rho/(20T)

Noise and epsilon expressions are kept identical to aim.run. Use exact integer
units with cap=lcm(10d,20T), warm=cap/(10d), select=measure=9cap/(20T).
Every measurement charges its full cost to each attribute it contains; it is
never divided by clique size. Selection charges every attribute. The scalar
counter is also recorded in treatment and may exceed rho; its largest
attribute counter must never exceed rho. Check every intermediate event.

Condition on a previous private transcript. A pair histogram and its public
linear transform are unchanged by a protected substitution outside that pair;
its conditional privacy cost for that coordinate is zero. Inside the pair,
the baseline Gaussian calibration supplies the declared rho bound. For every
coordinate the predictable filter caps the sum of conditional Gaussian and
selection costs at rho. Adaptive Renyi composition then bounds each protected
neighbor pair. Feasibility and stopping use only previous private selections
and public charges. Private-PGM refits and final sampling are postprocessing.
This argument does not transfer to whole-record replacement or add/remove DP.
Reference: Feldman and Zrnic, Individual Privacy Accounting via a Renyi Filter,
NeurIPS 2021, https://arxiv.org/abs/2008.11193 . A formal review of this
specialization remains a prerequisite for deployment beyond public benchmarks.

The public selection-cost bound gives a finite maximum number of rounds.
The first ten treatment selections and noisy releases must match scalar under
the same seed; any feasibility difference before then is a correctness failure.
Additional fits and runtime are an intended consequence and are reported.

## Stages

1. No-fit prediction: audit the baseline's saved selected pairs and compare
   scalar expenditure with maximum coordinate exposure, including all selection
   cost. Historical accuracy is not reused as a new control. Public unit tests
   cover disjoint pairs, hubs, malformed charges, and exhaustive tiny histories.
2. Integration: synthetic toy data only. Verify scalar parity with unmodified
   aim.run, matching first-ten selections/noisy-release hashes across arms,
   independent event-ledger audits, stopping and finite fitted predictions.
3. Pilot: full Adult data, rho=.01, seed 9000, both arms, same iterations as
   baseline. Verify baseline parity again. Pilot is a correctness/runtime check,
   not a significance test and not part of confirmation.
4. Confirmation, after pilot review: 2 datasets x 3 rho values x 20 seeds x
   2 arms = 240 fits. Seed IDs 100..119 are independent replication units of
   mechanism randomness, paired across arms. No outcome-based optional stopping.
   Arm order is counterbalanced by seed and budget index. Fits run serially
   per worker; each worker gets an isolated JAX cache. Failures are recorded and retried only unchanged; no pair is silently
   dropped. Final inference requires every planned pair in its comparison.

## Outcomes fixed before fitting

Primary: Adult at rho=.01; mean normalized three-way cell L1 on the fitted
model, using exactly the baseline workload. This tests the accounting effect on
broad fidelity within the same policy; it does not assert that cell error is
the best metric for every Blowfish application. Fit distributions are scored;
synthetic-row sampling is not mixed into the primary endpoint.

Primary estimand: mean across seeds of log(error_attribute/error_scalar).
Report exp(mean) and a two-sided 95% Student t interval on paired log ratios.
Practical success requires geometric mean ratio <=.95 and interval upper bound
<1, plus all privacy/parity audits passing. Twenty seeds are a fixed resource
choice, not a prospective power guarantee. Report every seed, raw differences,
ratio of arithmetic means and median ratio as descriptive sensitivity summaries.
Inspect paired log differences for extreme values and distributional problems;
retain the prespecified result and clearly qualify inference if assumptions fail.
No inferential interpretation is made for the one-pair pilot.

Secondary: remaining five dataset/rho comparisons, every ordered attribute's
range errors by width, one-way fidelity, rounds, repeated pairs, unique pairs,
per-attribute exposure and runtime. Report descriptively; do not turn favorable
secondary slices into the primary claim. No simultaneous inference across them
is claimed. Neither cells nor queries are independent experimental replicates.

If extra rounds are permitted but primary accuracy does not improve, the
accounting implementation may be correct while the utility hypothesis fails.
If first-ten parity fails or any cap is exceeded, no utility conclusion is valid.
If computational limits prevent completing treatment, report the feasibility
failure; do not silently add a guard or change the mechanism.

## Provenance

Each case records configuration/protocol, mechanism and data SHA-256 hashes,
policy/encoding metadata, runtime versions, selected pairs and every accountant
event. Raw counts and candidate scores are not exported by the mechanism.
Each individual benchmark run has its stated budget; releasing multiple runs
on confidential data would compose. Case files are written atomically, never
overwritten by default, and resumed
only under an identical study fingerprint. Main and the preservation branch
remain unchanged. Baseline mechanisms and old result files are not edited.

Design assistance: experimental-design, scientific-critical-thinking and
statistical-analysis skills; Kassis et al., Scientific Agent Skills (2026),
https://doi.org/10.48550/arXiv.2609.00065 .

## Deviations

None at protocol creation. Append any correctness-related changes here before
rerunning affected cases; changing this protocol invalidates result fingerprints.
