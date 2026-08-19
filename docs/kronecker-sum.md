# The Kronecker sum, and why the policy transform needs one

> **Advanced implementation note.** This material explains how `policy.py`
> avoids constructing an enormous matrix. It is not necessary for explaining
> the 2 × 2 experiment or its result; use it only when studying or modifying
> the graph-transform implementation.

The Blowfish transform releases `x_G = P_G⁻¹x` — weights on the edges of the
policy graph rather than counts on its cells. Computing that, and computing the
sensitivity `Δ₂` it must be calibrated to, both come down to solving with
`L⁻¹`, where `L = P_G P_Gᵀ` is the product graph's Laplacian.

`L` is cells × cells. On `age × hours` that is 6,862² — a 359 MB dense inverse.
On three attributes it is 90 GB, and on five it is 29,099 GB. So `L⁻¹` cannot be
formed, and this document is about why it doesn't have to be.

The short version: **the Cartesian product of graphs has a Laplacian that is a
Kronecker sum of the per-attribute Laplacians, exactly**, and a Kronecker sum
diagonalises in the product of the per-attribute eigenbases. Everything the
mechanism asks of `L⁻¹` becomes a contraction against a handful of small
matrices. `policy.Kron` is that idea, and nothing else.

---

## 1. What a Kronecker sum is

Start with the **Kronecker product**. For `A` (m × m) and `B` (n × n), `A ⊗ B`
is the mn × mn matrix built by replacing each entry `a_ij` with the block
`a_ij · B`. It is what you get when two independent systems are combined
multiplicatively.

The **Kronecker sum** is the additive analogue:

```
A ⊕ B  =  A ⊗ I_n  +  I_m ⊗ B
```

Each operator acts on its own factor and leaves the other alone. Extended to
several factors:

```
L₁ ⊕ L₂ ⊕ … ⊕ L_d  =  Σ_a  I ⊗ … ⊗ L_a ⊗ … ⊗ I
```

### Why a change of basis is needed at all

Applying a Kronecker sum needs no decomposition: `(⊕_a L_a) v` is just "apply
each small `L_a` along its own axis and add". Cheap, and no eigenvectors in
sight. The difficulty is that we need `L⁻¹`, not `L`.

**A Kronecker sum's inverse does not factor.** A Kronecker *product*'s does —
`(A ⊗ B)⁻¹ = A⁻¹ ⊗ B⁻¹`, which holds to 4.4e-16 numerically. The analogous
wish for `⊕` is simply false:

```
| inv(A ⊗ B)  −  inv(A) ⊗ inv(B) |  =  4.44e-16     factors
| inv(A ⊕ B)  −  inv(A) ⊕ inv(B) |  =  1.80e+00     does not
```

Not rounding error: the wishful answer carries 2.2 on the diagonal where the
true inverse has 0.44, and zeros where the true inverse is dense. **There is no
factored form of `L⁻¹` in the original basis.**

So what *is* cheap to invert? A diagonal matrix. And the eigenbasis is exactly
the coordinates in which a Kronecker sum becomes one: each `L_a` becomes
`diag(λ_a)`, and a Kronecker sum *of diagonals is diagonal*, with entries
`Σ_a λ_a`. On the toy above:

```
Qᵀ (A ⊕ B) Q   off-diagonal max = 5.9e-16
               diagonal = {1, 3, 2, 4, 4, 6}   = the outer sum of eigenvalues
```

Invert element-wise, rotate back. That is the whole trick, and it is why
eigenvectors appear: not because the spectrum is interesting, but because
diagonal is the only shape in which a *sum* of operators is cheap to invert.

`Q = ⊗_a Q_a` is never formed either — applying it is a sequence of small
per-axis contractions (`policy._rotate`).

If `Z v` were all that was needed, this could be avoided: conjugate gradient
inverts iteratively and only needs `L` applied, which is already cheap. But the
mechanism also needs `diag(Z)` and effective resistances, and those would cost
one solve per entry or a stochastic estimator. `Δ₂` is a privacy parameter, so
neither a solver tolerance nor a stochastic estimate is acceptable — see §7.
**The eigendecomposition is what makes the diagonal and the resistances
closed-form.** It is affordable only because the factors are at most 94 × 94.

### The eigenvalue property

If `L_a = Q_a Λ_a Q_aᵀ` for each factor, then

```
⊕_a L_a  =  (⊗_a Q_a) · diag( Σ_a λ_a )  · (⊗_a Q_a)ᵀ
```

### Concretely

Take a 3-value axis whose graph is the path `0—1—2`, and a 2-value axis whose
graph is `K₂`:

```
L_band = [ 1 -1  0 ]        L_flag = [ 1 -1 ]
         [-1  2 -1 ]                 [-1  1 ]
         [ 0 -1  1 ]
```

Their Kronecker sum is `L_band ⊗ I₂ + I₃ ⊗ L_flag`, a 6 × 6:

```
       (0,n) (0,y) (1,n) (1,y) (2,n) (2,y)
(0,n) [   2    -1    -1     0     0     0 ]
(0,y) [  -1     2     0    -1     0     0 ]
(1,n) [  -1     0     3    -1    -1     0 ]
(1,y) [   0    -1    -1     3     0    -1 ]
(2,n) [   0     0    -1     0     2    -1 ]
(2,y) [   0     0     0    -1    -1     2 ]
```

Two things to notice. The **off-diagonal −1s** are exactly the pairs differing
on one axis — `(0,n)–(0,y)` flips the flag, `(0,n)–(1,n)` steps the band — and
nothing else. And the **diagonal** is the sum of the two per-axis degrees:
`(1,n)` has degree 3 because band value 1 has two neighbours on the path and the
flag contributes one.

The spectra behave as promised:

```
eig(L_band) = {0, 1, 3}
eig(L_flag) = {0, 2}
outer sum   = {0, 1, 2, 3, 3, 5}      <- every aᵢ + bⱼ
eig(6 × 6)  = {0, 1, 2, 3, 3, 5}      computed directly
```

Six eigenvalues from five. At the sizes this project actually uses, 6,862 come
from 167.

**The eigenvectors multiply and the eigenvalues add.** A Kronecker *product* of
eigenvalues would be the analogous statement for `⊗`; for `⊕` it is an outer
*sum*. So the spectrum of a d-fold Kronecker sum is every way of picking one
eigenvalue from each factor and adding them — `Πk_a` numbers derived from
`Σk_a` numbers.

---

## 2. Why one shows up here

A Blowfish policy is one graph per attribute, and attributes combine by the
**graph Cartesian product**: two cells are adjacent iff they differ on exactly
one axis, and that axis's two values are joined in its own graph.

That adjacency rule is precisely the Kronecker sum's "each operator acts on its
own factor". Writing `L_a` for the Laplacian of attribute `a`'s own policy
graph, the product graph's Laplacian is

```
L_graph  =  ⊕_a L_a
```

This is an identity, not an approximation. `policy.py`'s self-test checks it and
the deviation is **exactly zero**:

| marginal | cells | `max |L_product − ⊕ₐLₐ|` |
|---|---|---|
| `education.num × income` | 32 | 0.00e+00 |
| `age × workclass` | 657 | 0.00e+00 |
| `age × hours.per.week` | 6,862 | 0.00e+00 |

and the eigenvalues do add, to 8.5e-14 — floating point, not method.

So a 6,862 × 6,862 Laplacian is fully described by a 73 × 73 and a 94 × 94 one.

---

## 3. What the bottom vertex adds

`L = P_G P_Gᵀ` is not quite `L_graph`. The graph carries an extra vertex `⊥`
meaning "this record is absent", and the bottom edges contribute to the
diagonal. What they contribute is the only thing that differs between the two
neighbour relations, and it decides how much work the inverse costs.

**Unbounded DP — one bottom edge per cell.** Every cell is joined to `⊥`, so

```
L  =  L_graph + I
```

In the eigenbasis this shifts every eigenvalue by one. Nothing else changes,
`λ_min = 1` exactly, and the inverse is `diag(1/(λ+1))` — a vector. This is the
easy case and it is why the unbounded arm is well conditioned by construction.

**Bounded DP — one bottom edge per connected component.** `n` is public, so a
record cannot appear or vanish; the ground edges exist only to make `L`
invertible, and there is one per component — the fewest that do. Then

```
L  =  L_graph + E Eᵀ
```

with `E` holding `c` indicator columns. In the eigenbasis that is a diagonal
plus a rank-`c` term, and the diagonal is singular on exactly the `c` null
modes — a graph has as many zero Laplacian eigenvalues as connected components,
and there is one ground per component, so the counts match by construction.
`Kron.__init__` asserts it.

Block-eliminating the invertible part (a Schur complement on the `c` null
modes) turns that into a diagonal plus rank `2c`. Either way the result has the
same shape:

```
L⁻¹  =  (⊗_a Q_a) · ( diag(d) + G Hᵀ ) · (⊗_a Q_a)ᵀ
```

held as the per-axis eigenvectors `Q_a`, a vector `d`, and two thin `k × 2c`
factors. Never as a `k × k`.

This is also why `iters=1000` is calibrated rather than arbitrary: under bounded
DP a connected marginal is grounded through a single edge, `L` is near-singular,
and mirror descent needs the steps. Only the `bounded-policy` arm feels it.

---

## 4. What the mechanism actually asks for

Three things, and none of them needs a row of `L⁻¹`.

**Apply `Z = L⁻¹` to a vector.** Rotate into the eigenbasis, scale, rotate back.
The rotation is `_rotate`, a sequence of `tensordot` contractions against each
`Q_a` in turn — never the `⊗_a Q_a` matrix itself.

**The diagonal of `Z`**, for `Δ₂` under unbounded DP. `Z[u,u]` for every cell at
once is a contraction of `d` against the *element-wise squared* eigenvectors,
plus a correction term per rank-one factor. `Kron.diagonal`.

**Effective resistances**, for `Δ₂` in general. `Δ₂` is the max column L2 norm
of `P_G⁻¹`, and expanding one column gives `cᵀZc` — the effective resistance of
that edge. One *axis* edge `(p,q)` is a whole column of product edges, one per
combination of the other axes' coordinates, and all of them share the same
per-axis factor `Q_a[p] − Q_a[q]`. So the entire batch comes out of one
contraction. `Kron.resistances`.

---

## 5. A worked example, end to end

The same toy, now as an actual policy graph, with every number below produced by
the code in `policy.py`.

**The schema.** `band` is ordinal with a threshold graph at θ=1 — so only
adjacent values are indistinguishable, giving the path `0—1—2`. `flag` is
binary with a complete graph, `K₂`. Cells are laid out in **C order**, so cell
index is `band × 2 + flag`:

```
0 = (band 0, n)   1 = (band 0, y)   2 = (band 1, n)
3 = (band 1, y)   4 = (band 2, n)   5 = (band 2, y)
```

**The product graph.** `policy.product_edges` returns seven policy edges:

```
(0,1) (2,3) (4,5)      flag flips, one per band value
(0,2) (2,4)            band steps, with flag = n
(1,3) (3,5)            band steps, with flag = y
```

Rebuilding the Laplacian from that edge list gives back the 6 × 6 in §1
exactly — `max |rebuilt − Kronecker sum| = 0.0`. That equality is the whole
justification for the factorisation, and it is checked, not assumed.

**The bottom vertex.** Under unbounded DP every cell also joins `⊥` (vertex 6),
adding six more edges for thirteen in total, and `L = L_graph + I`. The
eigenvalues shift by exactly one:

```
eig(L_graph) = {0, 1, 2, 3, 3, 5}
eig(L)       = {1, 2, 3, 4, 4, 6}
d = 1/(λ+1)  = {1.0000, 0.3333, 0.5000, 0.2500, 0.2500, 0.1667}
```

That vector `d` — six numbers, plus the two small eigenvector matrices — is what
`Kron` stores **instead of** `Z = L⁻¹`, which is:

```
        0.4444  0.1806  0.1528  0.0972  0.0694  0.0556
        0.1806  0.4444  0.0972  0.1528  0.0556  0.0694
Z   =   0.1528  0.0972  0.3611  0.1389  0.1528  0.0972
        0.0972  0.1528  0.1389  0.3611  0.0972  0.1528
        0.0694  0.0556  0.1528  0.0972  0.4444  0.1806
        0.0556  0.0694  0.0972  0.1528  0.1806  0.4444
```

Dense and structureless. `Kron.diagonal()` recovers its diagonal —
`{0.4444, 0.4444, 0.3611, 0.3611, 0.4444, 0.4444}` — without forming a row of
it, by contracting `d` against the element-wise squared eigenvectors.

**Effective resistances, and `Δ₂`.** One *axis* edge is a whole column of
product edges, so each returns a vector:

| axis edge | resistances |
|---|---|
| `band` `(0,1)` and `(1,2)` | 0.5000 each, for both flag values |
| `flag` `(0,1)` | 0.5278, 0.4444, 0.5278 — one per band value |
| bottom edges | `diag(Z)`, max 0.4444 |

```
Δ₂ = √(max over all moves) = √0.527778 = 0.7265
```

Read the `flag` row: flipping the flag is *harder to hide* at band 0 and band 2
(0.5278) than at band 1 (0.4444), because the ends of a path are less well
connected than its middle. **`Δ₂` is set by the worst-connected place in the
graph**, which is the same reason a partition is pinned at 1 by its smallest
block and a tree gives exactly 1.

Every one of those numbers matches a dense `L⁻¹` computed directly to 5.6e-17 —
the solve, the diagonal and the resistances alike. On this toy the saving is
small, 13 stored numbers against 36, but the ratio is `Σₐkₐ²` against
`(Πₐkₐ)²`; §6 is what that becomes at real sizes.

---

## 6. What it costs

| marginal | cells | `Kron` stores | dense `L⁻¹` would be | build |
|---|---|---|---|---|
| `age × hours.per.week` | 6,862 | 164 KB | 359 MB | 0.00 s |
| `+ education.num` | 109,792 | 970 KB | 90 GB | 0.21 s |
| the original five attributes | 1,976,256 | 15.2 MB | 29,099 GB | 3.08 s |

`Σ_a k_a²` instead of `(Π_a k_a)²`. The 105 policy graphs a sweep needs — 14
one-way and 91 two-way, in both neighbour relations — build in 3.5 s and 60 MB.

What still scales is the **edge list**, `O(E)`, and that is not an
implementation detail: the released quantity is literally one number per edge.
419,243 edges across the sweep's graphs. The ceiling is real, it is just three
orders of magnitude further out.

---

## 7. Why not a sparse solver, or a sketch

`L` is sparse and positive definite, so a sparse Cholesky or a conjugate-gradient
solve is the obvious alternative, and effective resistances have well-known
randomised estimators (Spielman–Srivastava). All are rejected for the same
reason:

**`Δ₂` is a privacy parameter.** It sets the noise scale. An approximation that
comes in low silently weakens the guarantee, and no test downstream would catch
it — the numbers would simply look slightly better. A sketch with a
`(1 ± ε)` bound is not usable here unless the error is one-sided and the
conservative side is taken, which throws away the accuracy the sketch was for.

The Kronecker route computes resistances in **closed form** from the exact
eigendecompositions of matrices that are at most 94 × 94. It is exact up to
floating point, and that is checkable — which is the next section.

---

## 8. How it is checked

`policy.py`'s self-test builds the dense `Z` — the very object the class exists
to avoid — for every 1-way and 2-way marginal in both relations, and compares:

```
max |Z v         - dense| = 7.53e-13
max |diag Z      - dense| = 6.00e-15
max |resistance  - dense| = 1.40e-14
```

`Kron.dense()` exists solely as that oracle, and is used nowhere else. The
comparison is affordable precisely because it is confined to the sizes a dense
inverse can still reach; past that the test switches to demonstrating the
marginals a dense inverse never could have held.

The round trip is checked separately — `P_G x_G` must return every cell, not
just some — at ~1e-11, driven by `cond(L)` rather than by the method.

---

## 9. Where this lives in the code

| | |
|---|---|
| `policy.axis_laplacian(a, sch)` | `L_a` for one attribute, `k_a × k_a` |
| `policy._rotate` | apply `⊗_a M_a` to a tensor, one `tensordot` per axis |
| `policy.Kron` | the factorisation: `pack`, `solve`, `diagonal`, `resistances` |
| `policy.Graph` | the edge list, `Δ₂`, the SELECT penalty, `transform`/`back` |
| `pgm.Transform` | the same solve in `jnp`, so `mbi` can differentiate it |

`Kron.pack(xp)` converts the stored arrays to numpy or `jax.numpy`, which is
what lets the identical factorisation serve both the eager read path and the
jitted fit.

---

Builds on: Design of Policy-Aware Differentially Private Algorithms (Haney,
Machanavajjhala, Ding, 2015) for the transform; standard spectral graph theory
for the Cartesian product identity.
