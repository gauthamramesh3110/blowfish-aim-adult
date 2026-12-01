# Smooth contributions for Blowfish AIM

Discussion proposal | 25 November 2026

Can AIM learn a more accurate distribution by measuring smooth contributions instead of ordinary counts? The idea combines two choices: a query that changes gradually when a value moves, and a Blowfish policy that requires protection only for nearby substitutions. The sensitivity calculations below are established for the toy query; the synthesis benefit remains a research question.

## 1. Replace a hard count with a small spread

An ordinary histogram puts a person's whole contribution in one bucket. Changing age 25 to 26 removes one count from bucket 25 and adds one to bucket 26.

Instead, give each person a small bell-shaped contribution: 50% at their age and 25% at each neighboring age. The contribution still totals one.

| Person's age | Bucket 24 | Bucket 25 | Bucket 26 | Bucket 27 |
| --- | --- | --- | --- | --- |
| 25 | 0.25 | 0.50 | 0.25 | 0 |
| 26 | 0 | 0.25 | 0.50 | 0.25 |

The patterns overlap. A one-year move changes the released totals less abruptly than a hard count. Wider patterns would spread weight farther, potentially reducing changes further but revealing less fine detail.

## 2. Sum the contributions and add noise

Suppose the private dataset contains two people aged 25 and one aged 26. Add their contributions, then add noise to the resulting totals:

| Measurement | Bucket 24 | Bucket 25 | Bucket 26 | Bucket 27 |
| --- | --- | --- | --- | --- |
| Combined contributions | 0.50 | 1.25 | 1.00 | 0.25 |
| Example noisy release | 0.60 | 1.10 | 1.05 | 0.30 |

The noise values are illustrative. Actual Gaussian noise is calibrated to the largest change permitted by the privacy policy. Noise is added to aggregate bucket totals, not separately to each person, and it does not simply shift the center of a bell.

## 3. Fit ordinary records to the smooth measurement

AIM's model still represents ordinary ages. To assess a proposed distribution, apply the same smoothing rule to its predicted counts and compare the result with the noisy release.

A guess of two people aged 25 and one aged 26 predicts [0.50, 1.25, 1.00, 0.25]. A guess of three people aged 25 predicts [0.75, 1.50, 0.75, 0]. The first guess better explains this example. The fitted model must explain all collected measurements together and preserve the known total of three people.

The model is told that these are blended measurements. A contribution in bucket 24 does not establish that anyone actually has age 24. Smoothing can make different populations harder to distinguish, so recovery is not guaranteed.

<!-- pagebreak -->

## 4. Where Blowfish contributes

For this proposal, the dataset size is fixed and public. Standard bounded DP protects replacement of any age by any other age. A distance-threshold Blowfish policy protects replacements whose age difference is at most theta. For theta = 1, age 25 to 26 is directly protected; age 25 to 60 is not a single protected substitution. More distant values still have indirect protection along chains of policy edges.

Smoothing reduces sensitivity even under standard DP. Blowfish supplies an additional reduction when protected substitutions move the smooth pattern less than arbitrary substitutions do.

| Query | Protected replacements | L2 sensitivity |
| --- | --- | --- |
| Ordinary histogram | Any age to any age | 1.414 |
| Ordinary histogram | Only one-year moves | 1.414 |
| Smooth histogram | Any age to any age | 0.866 |
| Smooth histogram | Only one-year moves | 0.500 |

Changing the query accounts for 1.414 to 0.866. Restricting the protected replacements through Blowfish accounts for 0.866 to 0.500. These are separate effects.

For age 25 to 26, the smooth totals change by [-0.25, -0.25, +0.25, +0.25]. Their L2 change is sqrt(4 x 0.25 squared) = 0.50. In the aggregate histogram, everyone else's contribution cancels. For hard counts, the change is [-1, +1], with L2 size sqrt(2) = 1.414.

At a fixed measurement budget rho, Gaussian noise standard deviation is sensitivity / sqrt(2 rho). Therefore the policy-specific sensitivity reduction translates directly into less measurement noise.

## 5. What happens when theta increases

Sensitivity is the largest change over every protected replacement, not just the move from 25 to 26.

| Threshold | Largest L2 change | Noise SD relative to the same smooth query under standard DP |
| --- | --- | --- |
| theta = 1 | 0.500 | 58% |
| theta = 2 | 0.791 | 91% |
| theta = 3 or more | 0.866 | 100% |

A two-year move leaves only one overlapping bucket. For a three-year move, the patterns no longer overlap and the sensitivity reaches the arbitrary-replacement maximum. At theta = 3, this particular smoothing rule gives no extra noise reduction from Blowfish.

All numbers are for count queries on a unit-spaced age grid with at least four possible ages. Keep one extra output bucket beyond each end so the same 25%-50%-25% rule applies everywhere. Truncating or renormalizing endpoint patterns requires recalculating sensitivity. For proportions, divide these sensitivities by the public dataset size.

A wider pattern could retain overlap at larger theta, but also make fine structure harder to recover. That is the trade-off to investigate.

<!-- pagebreak -->

## 6. Concrete research question

**For a fixed distance-threshold policy, can smooth marginal measurements improve AIM's final accuracy, and how should smoothing width be chosen relative to theta?**

The mechanism hypothesis is that nearby protected substitutions produce smaller changes in smooth measurements, allowing less noise. The utility hypothesis is that this reduction outweighs the ambiguity introduced by smoothing. The first hypothesis can be checked from public query definitions; the second requires experiments.

## 7. What we would implement and test

**Start with a small prototype.** Use one ordered variable, public bounds and thresholds, and several publicly fixed smoothing widths. Test smooth populations, separated groups and sharp spikes. Compare the following at the same measurement budget:

| Arm | Measurement | Privacy calibration |
| --- | --- | --- |
| A | Ordinary counts | Standard bounded DP |
| B | Ordinary counts | Threshold Blowfish |
| C | Smooth contributions | Standard bounded DP |
| D | Identical smooth contributions | Threshold Blowfish |

C versus D isolates the policy's additional noise benefit. B versus D tests smoothing under the same policy. A versus C tests smoothing under standard DP. DP and Blowfish protect different replacements; matching rho does not make their guarantees identical.

**Then integrate with AIM.** Extend to age and working hours, spreading contributions across nearby cells. Start with a public measurement schedule before adaptive selection. Under a product policy, a protected substitution changes one attribute at a time; joint sensitivity must be recalculated.

Implement a public smoothing operator, exact sensitivity calculation, Gaussian release, and model fitting against the same smoothed query. The PGM interface already accepts matrix queries. AIM's noise penalty and annealing need adaptation; initially keep conservative private-selection accounting. Width selection from private data would also need accounting.

**Measure final accuracy.** Primary: error on original, unsmoothed age ranges, separated by range width. Also measure original cell error, preservation of spikes, and Wasserstein-1 distance (how far probability mass moves). Add dependence accuracy in two dimensions. Use paired repetitions. Score fitted distributions first and synthetic-sampling error separately.

The result should show when smoothing helps, when it erases useful detail, and whether the benefit remains after accounting for what standard DP gains from the same smoothing.

## 8. Relationship to existing work

This follows BF-Soft's principle of gradual fractional contributions. Here AIM fits fixed marginal measurements, rather than votes for evolving candidates. Haney's transformation is not required. A possible contribution is a measurement-and-reconstruction design with demonstrated accuracy benefits; smoothing alone is not a novelty claim.

Preparation: Codex assisted with this note, using experimental-design and critical-appraisal guidance from Kassis, Agarwal, He, Patel and Brueckner (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065. This authoring resource is not evidence for the mechanism's utility.
