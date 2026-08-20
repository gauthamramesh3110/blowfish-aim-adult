# Adult data and policy

Adult has 32,561 rows and 14 encoded attributes. All four experiment arms use
the same records and preprocessing. See the [shared method](../README.md) and
the [measured result](RESULT.md).

The executable declaration is
[`datasets/adult.py`](../../../mechanism/datasets/adult.py).

## Data choices

- `education` is dropped because it duplicates `education.num`; the numeric
  version is retained as an ordered attribute.
- Age, hours, and education are encoded by observed-value rank. `fnlwgt`,
  `capital.gain`, and `capital.loss` use quantile bins; zero has its own bin for
  the two zero-inflated capital columns.
- `?` is kept as a category and placed in an “unclear” partition block.
- Observed ranks and quantile edges are learned from the data without a
  separate privacy budget. A deployment should declare them publicly or learn
  them privately.
- The implied joint has `9.413e14` cells and is never formed. The largest
  measured transform is `age × hours.per.week`, with 6,862 cells.

## Attribute policies

| Attribute | Domain | Policy |
|---|---:|---|
| `age` | 73 observed values | threshold `theta=7` |
| `hours.per.week` | 94 observed values | threshold `theta=8` |
| `education.num` | 16 levels | threshold `theta=2` |
| `workclass` | 9 | partition: 4 blocks |
| `income` | 2 | full |
| `fnlwgt` | 20 bins | threshold `theta=2` |
| `capital.gain` | 9 bins | threshold `theta=2` |
| `capital.loss` | 10 bins | threshold `theta=2` |
| `marital.status` | 7 | full |
| `occupation` | 15 | partition: 5 blocks |
| `relationship` | 6 | full |
| `race` | 5 | full |
| `sex` | 2 | full |
| `native.country` | 42 | partition: 5 blocks |

Threshold graphs are used only where nearby values have a natural meaning.
Sensitive nominal attributes—including income, race, and sex—use full graphs.

### Partition blocks

- `workclass`: Government; Private; Self-employed; Not clearly employed.
- `occupation`: Professional; Admin/sales; Blue collar; Service; Unclear.
- `native.country`: North America; Latin America; Europe; Asia; Unclear.

Under bounded privacy these blocks are disclosed exactly. The three partition
attributes affect 39 of 105 one- and two-way marginals; a marginal containing
two partitions discloses their joint block. Under unbounded privacy, the
absent-record vertex reconnects the blocks, so this exact disclosure does not
occur. If the bounded disclosure is unacceptable, the policy must use a full
graph instead.

## Reference values

These values are regression checks for the module self-tests. The sensitivity
and penalty values are data-independent and must reproduce exactly.

### Dataset invariants

```text
n                = 32561
domain           = (73, 94, 16, 9, 2, 20, 9, 10, 7, 15, 6, 5, 2, 42)
implied joint    = 9.413e14 cells                  # never formed
income           = [24720, 7841]                   # <=50K, >50K
workclass        = [960, 1298, 2093, 22696, 2541, 1116, 14, 7, 1836]
age              = 73 distinct, 17..90 (89 absent), quartiles 28 / 37 / 48
hours.per.week   = 94 distinct, 1..99 ({69,71,79,83,93} absent), quartiles 40 / 40 / 45
education.num    = 16 distinct, 1..16, quartiles 9 / 10 / 12
capital.gain     = bin 0: 29,849 rows; bins 1–8: 294..608 rows
capital.loss     = bin 0: 31,042 rows; bins 1–9: 137..221 rows
fnlwgt           = 20 bins, 1,625..1,631 rows each
every attribute = observed distinct values equal the declared domain size
```

### Policy graphs

| Attribute | `k` | Edges | `Delta2` unbounded | `Delta2` bounded | Penalty |
|---|---:|---:|---:|---:|---:|
| age | 73 | 556 | 0.4604 | 0.4872 | 274.7 |
| hours.per.week | 94 | 810 | 0.4376 | 0.4604 | 377.9 |
| education.num | 16 | 45 | 0.6802 | 0.7862 | 34.3 |
| workclass | 9 | 16 | 1.0000 | 1.0000 | 14.2 |
| income | 2 | 3 | 0.8165 | 1.0000 | 2.8 |
| fnlwgt | 20 | 57 | 0.6802 | 0.7862 | 43.2 |
| capital.gain | 9 | 24 | 0.6802 | 0.7862 | 18.6 |
| capital.loss | 10 | 27 | 0.6802 | 0.7862 | 20.9 |
| marital.status | 7 | 28 | 0.5000 | 0.5345 | 18.5 |
| occupation | 15 | 33 | 0.8165 | 1.0000 | 27.2 |
| relationship | 6 | 21 | 0.5345 | 0.5774 | 14.7 |
| race | 5 | 15 | 0.5774 | 0.6325 | 11.2 |
| sex | 2 | 3 | 0.8165 | 1.0000 | 2.8 |
| native.country | 42 | 258 | 0.8165 | 1.0000 | 138.5 |

Selected two-way checks (`Delta2` values are unbounded / bounded):

```text
age × hours.per.week       6862 cells  104532 edges  0.3444 / 0.3557
hours × native.country     3948 cells   54324 edges  0.4541 / 0.4893
age × native.country       3066 cells   39120 edges  0.4759 / 0.5157
hours × fnlwgt             1880 cells   19678 edges  0.4191 / 0.4436
hours × education.num      1504 cells   15686 edges  0.4191 / 0.4436
age × education.num        1168 cells   11013 edges  0.4367 / 0.4642
race × sex                   10 cells      35 edges  0.5774 / 0.6547
income × sex                  4 cells       8 edges  0.7303 / 0.8660
```

### Convergence and smoke test

At `rho=0.16`, seed 0, the bounded-policy workload error is `0.2977` with 300
fit iterations and `0.1888` with 1,000. The other three arms change by less
than 3%, so the bounded-policy arm sets `iters=1000`. Raising it to 3,000 does
not materially change the fit.

At `rho=0.04`, seed 0, `unbounded-standard` must reproduce:

```text
age one-way L1             = 0.0529
(age, education, income)   = 0.3302
three-way workload error   = 0.1961
distinct selected marginals = 10
```

### Core invariants

| Check | Tolerance or expected value |
|---|---|
| `P_G x_G` reconstructs every cell | maximum absolute error `< 1e-10` |
| `L @ solve(v)` reconstructs `v` | maximum absolute error `< 1e-8` |
| Bottom-edges-only graph | `Delta2 = 1`, penalty = cell count |
| `income` (`K2` plus two bottom edges) | `Delta2 = 0.8165` |
| Joint and income counts | 32,561; 24,720 / 7,841 |
| Private-PGM marginal order | matches product-edge C order |
| Private-PGM query and adjoint | equal `Graph.transform` and `Graph.back` |

The saved Adult sweep predates the dense solver. A four-arm check at
`rho=0.16`, seed 0 selected the same marginals and changed workload errors by
at most `5.3e-7`; the full sweep has not been regenerated on this backend.
