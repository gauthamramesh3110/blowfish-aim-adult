# The Kronecker sum, and why the policy transform needs one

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

The property that matters is what it does to eigenvalues. If `L_a = Q_a Λ_a Q_aᵀ`
for each factor, then

```
⊕_a L_a  =  (⊗_a Q_a) · diag( Σ_a λ_a )  · (⊗_a Q_a)ᵀ
```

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

## 5. What it costs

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

## 6. Why not a sparse solver, or a sketch

`L` is sparse and positive definite, so a sparse Cholesky is the obvious
alternative, and effective resistances have well-known randomised estimators
(Spielman–Srivastava). Both are rejected for the same reason:

**`Δ₂` is a privacy parameter.** It sets the noise scale. An approximation that
comes in low silently weakens the guarantee, and no test downstream would catch
it — the numbers would simply look slightly better. A sketch with a
`(1 ± ε)` bound is not usable here unless the error is one-sided and the
conservative side is taken, which throws away the accuracy the sketch was for.

The Kronecker route computes resistances in **closed form** from the exact
eigendecompositions of matrices that are at most 94 × 94. It is exact up to
floating point, and that is checkable — which is the next section.

---

## 7. How it is checked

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

## 8. Where this lives in the code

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
