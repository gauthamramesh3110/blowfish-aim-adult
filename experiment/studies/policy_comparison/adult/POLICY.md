# Adult data and policy

This study uses the 32,561-row training split of Becker, B. & Kohavi, R.
(1996), [*Adult*](https://archive.ics.uci.edu/dataset/2/adult) [Dataset], UCI Machine
Learning Repository. It has 14 encoded attributes. All four experiment arms
use the same records and preprocessing. See the
[shared method](../README.md) and
the [measured result](RESULT.md).

The executable declarations are [`encoding.py`](encoding.py) for bins and
[`policy_spec.py`](policy_spec.py) for threshold radii.

## Data choices

- `education` is dropped because it duplicates `education.num`; the numeric
  version is retained as an ordered attribute.
- Ordered domains use public fixed-width bins: five years for age, five hours
  for weekly hours, one education level, 50,000 census-weight units, $10,000
  of capital gain, and $500 of capital loss.
- Zero is part of the first capital bin; it is not treated specially.
- `?` remains an ordinary category. Categorical values receive deterministic
  codes, and every categorical attribute gets a full graph by default.
- Empty numeric bins remain graph vertices. This preserves the declared raw
  distance instead of making values on opposite sides of a gap adjacent.
- The implied joint has `7.316e13` cells and is never formed. The largest
  measured transform is `fnlwgt × native.country`, with 1,260 cells.

## Attribute policies

| Attribute | Domain | Policy |
|---|---:|---|
| `age` | 16 five-year bins over `[15, 95)` | threshold `theta=2` (two bands) |
| `hours.per.week` | 20 five-hour bins over `[0, 100)` | threshold `theta=2` (two bands) |
| `education.num` | 16 one-level bins over `[1, 17)` | threshold `theta=2` |
| `workclass` | 9 | full |
| `income` | 2 | full |
| `fnlwgt` | 30 bins of 50,000 over `[0, 1,500,000)` | threshold `theta=2` (two bands) |
| `capital.gain` | 10 bins of $10,000 over `[0, 100,000)` | threshold `theta=1` (adjacent bands) |
| `capital.loss` | 10 bins of $500 over `[0, 5,000)` | threshold `theta=2` (two bands) |
| `marital.status` | 7 | full |
| `occupation` | 15 | full |
| `relationship` | 6 | full |
| `race` | 5 | full |
| `sex` | 2 | full |
| `native.country` | 42 | full |

Threshold graphs are used only where nearby values have a natural meaning.
Every categorical attribute uses a full graph. Threshold graphs are reserved
for attributes whose fixed-width numeric scale gives adjacency a clear meaning.
`theta` counts encoded bands: values in one band are identical to the
mechanism, and graph distance is between band indices rather than raw endpoints.

## Reference values

These values are regression checks for the module self-tests. The sensitivity
and penalty values are data-independent and must reproduce exactly.

### Dataset invariants

```text
n                = 32561
domain           = (16, 9, 30, 16, 7, 15, 6, 5, 2, 10, 10, 20, 42, 2)
order            = age, workclass, fnlwgt, education.num, marital.status,
                   occupation, relationship, race, sex, capital.gain,
                   capital.loss, hours.per.week, native.country, income
implied joint    = 7.316e13 cells                  # never formed
income           = [24720, 7841]                   # <=50K, >50K
workclass        = [1836, 960, 2093, 7, 22696, 1116, 2541, 1298, 14]
                   # sorted codes: ?, Federal, Local, Never, Private,
                   # Self-emp-inc, Self-emp-not-inc, State, Without-pay
age              = 16 occupied five-year bins, counts 8..4,338
hours.per.week   = 20 occupied five-hour bins, counts 20..15,835
education.num    = 16 occupied one-level bins, counts 51..10,501
fnlwgt           = 30 declared bins, 28 occupied, counts 1..8,201 when occupied
capital.gain     = 10 declared bins, 6 occupied; first bin has 31,791 rows
capital.loss     = 10 declared bins, 9 occupied; first bin has 31,053 rows
```

### Policy graphs

The column and penalty entries below are for the unbounded construction, which
adds one ground column per cell. The bounded construction adds only one anchor
column, so its column count and penalty differ; both sensitivities are shown.

| Attribute | `k` | Unbounded columns | `Delta2` unbounded | `Delta2` bounded | Unbounded penalty |
|---|---:|---:|---:|---:|---:|
| age | 16 | 45 | 0.6802 | 0.7862 | 34.3 |
| hours.per.week | 20 | 57 | 0.6802 | 0.7862 | 43.2 |
| education.num | 16 | 45 | 0.6802 | 0.7862 | 34.3 |
| workclass | 9 | 45 | 0.4472 | 0.4714 | 27.0 |
| income | 2 | 3 | 0.8165 | 1.0000 | 2.8 |
| fnlwgt | 30 | 87 | 0.6802 | 0.7862 | 65.6 |
| capital.gain | 10 | 19 | 0.7862 | 1.0000 | 16.7 |
| capital.loss | 10 | 27 | 0.6802 | 0.7862 | 20.9 |
| marital.status | 7 | 28 | 0.5000 | 0.5345 | 18.5 |
| occupation | 15 | 120 | 0.3536 | 0.3651 | 58.1 |
| relationship | 6 | 21 | 0.5345 | 0.5774 | 14.7 |
| race | 5 | 15 | 0.5774 | 0.6325 | 11.2 |
| sex | 2 | 3 | 0.8165 | 1.0000 | 2.8 |
| native.country | 42 | 903 | 0.2157 | 0.2182 | 272.2 |

Selected two-way checks (column counts are unbounded; `Delta2` values are
unbounded / bounded):

```text
age × hours.per.week        320 cells    1492 columns  0.5747 / 0.6361
hours × native.country      840 cells   19614 columns  0.2303 / 0.2401
age × native.country        672 cells   15666 columns  0.2303 / 0.2401
fnlwgt × native.country    1260 cells   29484 columns  0.2303 / 0.2401
hours × fnlwgt              600 cells    2850 columns  0.5747 / 0.6361
age × education.num         256 cells    1184 columns  0.5747 / 0.6361
race × sex                    10 cells      35 columns  0.5774 / 0.6547
income × sex                   4 cells       8 columns  0.7303 / 0.8660
```

### Result status

The committed 100-run sweep uses this fixed-width, threshold-only policy. Its
measured utility is documented in [`RESULT.md`](RESULT.md).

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

The algebraic invariants above and the saved utility sweep are current.
