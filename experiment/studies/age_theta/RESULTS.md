# Bounded age-threshold results

The current study fixes `rho=0.16`, uses bounded DP and five seeds, and changes
only age's threshold radius. Errors are means over all age intervals in each
width stratum. Ratios are policy-aware AIM divided by the shared standard-DP AIM
baseline, so values below one are better.

![Absolute age-range error by theta](../../../docs/figures/age_theta/range-error-by-theta.svg)

![Policy-to-standard-DP error ratio grid](../../../docs/figures/age_theta/range-ratio-grid.svg)

| theta | width 1–2 | width 3–5 | width 6–10 | width 11–20 | width >20 | >20 wins |
|---:|---:|---:|---:|---:|---:|---:|
| 1  | 0.50 | 0.30 | 0.19 | 0.12 | 0.09 | 5/5 |
| 2  | 0.69 | 0.46 | 0.29 | 0.18 | 0.13 | 5/5 |
| 4  | 0.77 | 0.62 | 0.44 | 0.27 | 0.19 | 5/5 |
| 7  | 0.93 | 0.79 | 0.57 | 0.37 | 0.28 | 5/5 |
| 10 | 0.90 | 0.77 | 0.65 | 0.48 | 0.36 | 5/5 |
| 20 | 1.19 | 1.15 | 0.97 | 0.73 | 0.83 | 4/5 |
| 40 | 1.06 | 1.06 | 0.99 | 0.90 | 1.13 | 2/5 |
| 72 | 0.96 | 0.98 | 0.93 | 0.80 | 1.07 | 3/5 |

The standard-DP mean errors for widths `1–2`, `3–5`, `6–10`, `11–20`, and
`>20` are respectively `19.4`, `34.0`, `53.9`, `86.7`, and `113.4` records.
At the project's current theta of 7, the widest-range mean is `32.0` records.

The utility trend is strong but must not be read as a free optimization:
smaller theta directly protects fewer age substitutions and is therefore a
weaker privacy policy. Theta 1 has the lowest error, while theta 40 and the
complete age graph at theta 72 lose the wide-range advantage over standard-DP AIM.

AIM selected exactly one marginal containing age in every recorded run, so the
curve is not explained by changing how often age was selected. It reflects the
measurement policy and reconstruction geometry.

Source: `experiment/results/age_theta/sweep.json`. Reproduce the table with
`experiment/studies/age_theta/analyze.py`.
