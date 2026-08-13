# Archive

Frozen copies of superseded runs. Nothing here is maintained; each directory is
a snapshot of the docs and figures as they stood when that experiment was the
current one. The live documents are in `docs/`.

## `five-attribute/`

The 2×2 experiment on **five attributes** — age, hours.per.week, education.num,
workclass, income — which is what the project ran until the attribute set was
widened to all fourteen.

Superseded because the reduced set had stopped being a constraint and became
only a scope decision. Three changes removed the reasons for it, in order:

1. the dense-joint MLE was replaced by Private-PGM, so inference no longer
   carries the joint (commit `56ff53e`);
2. nothing forms the joint at all — metrics project from the model and the data
   alike (commit `73bdc2b`);
3. the policy transform's `Z` stopped being a dense cells × cells inverse and
   became a Kronecker factorisation of the product graph's Laplacian
   (commit `2fec171`).

After (3) the mechanism was `O(E)` in the edge list and nothing in it scaled
with the domain product, so the five-attribute restriction was retired.

Corresponding sweeps live in `experiment/results/archive/`:

| file | what produced it |
|---|---|
| `sweep-mle.json` | five attributes, dense-joint MLE inference |
| `sweep-5attr.json` | five attributes, Private-PGM + Kronecker transform |

Read the archived `experiment-results.md` for what those numbers said. The
headline finding there — the transform costs a little cell-level accuracy and
buys wide-interval range accuracy, and the relaxation is worth something against
bounded DP but nothing against unbounded — is what the fourteen-attribute run
re-tests.
