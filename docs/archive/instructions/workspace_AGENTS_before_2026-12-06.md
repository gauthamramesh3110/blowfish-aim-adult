# AGENTS.md

## Conversation preferences

- Keep conversations and answers short, focused, and easy to follow.
- When answering questions, give the direct answer with just enough explanation
  for the user to ask a follow-up. Avoid information dumps, exhaustive lists,
  and unsolicited background.
- Explain one idea or step at a time. Let the user lead the pace and direction
  through follow-up questions so understanding develops gradually.
- Include essential context and caveats concisely without overwhelming the user.
- Give longer or more detailed explanations when the user explicitly asks for them.

## Research skill preferences

For work in this folder and its subfolders, automatically use the installed
research skills when they are relevant to the task:

- `experimental-design`: planning experiments, controls, ablations, parameter
  sweeps, and confirmation protocols.
- `statistical-analysis`: analyzing experiment results, paired comparisons,
  effect sizes, confidence intervals, and multiple comparisons.
- `scientific-critical-thinking`: reviewing methods, assumptions, confounders,
  privacy and utility claims, and whether conclusions follow from the evidence.
- `literature-review`: researching related work, synthesizing papers, checking
  citations, and assessing novelty against published research.
- `scientific-visualization`: creating or reviewing research figures, uncertainty
  displays, and publication exports from actual experiment data.

Choose the relevant skills for each task; do not require the user to name them
in every prompt. Read the selected skill's `SKILL.md` before applying it and
briefly state which skills are being used. Follow any additional instructions
in a subfolder's `AGENTS.md`.

## Active AIM experiment (2026-12-01)

The user authorized a fresh experiment branch from the understood baseline.

- Active repository: [blowfish-aim-adult](blowfish-aim-adult/), on
  `experiment/aim-attribute-accounting`, based on main commit
  `48f304e3efcf0f77eb4266b1e43e0957420ede1b`. Main must remain unchanged.
- Read the active repository's AGENTS.md and the new experiment's
  [adaptive README](blowfish-aim-adult/experiment/studies/adaptive_accounting/README.md),
  [protocol](blowfish-aim-adult/experiment/studies/adaptive_accounting/PROTOCOL.md),
  and [reference audit](blowfish-aim-adult/experiment/studies/adaptive_accounting/REFERENCE_AUDIT.md).
- The primary comparison is now fully adaptive AIM with scalar versus
  per-attribute accounting. The archived adaptive core and its three necessary
  helpers are byte-pinned in a separate subpackage; scalar parity is required.
  Query banks, smoothing and range reranking are excluded. Baseline mechanism
  files remain unchanged. Both arms retain the bounded Cartesian product policy.
- The completed [fixed-schedule pilot](blowfish-aim-adult/experiment/studies/attribute_accounting/PILOT.md)
  remains a supporting ablation, with fingerprint 8207e1de4002 preserved. Its
  confirmation sweep is on hold; do not pool it with adaptive results.
- Keep the privacy scope explicit: one attribute of one record changes per
  protected edge. This is more relaxed than whole-record bounded DP. Adult
  uses the baseline's six ordered-attribute threshold policies, not age alone.
- Initial setup runs a paired Adult pilot plus correctness and postprocessing
  checks. The 240-fit confirmation grid is prepared separately from that pilot.
- Older work remains preserved on `archive/aim-research-2026-12-01`, commit
  `78ab1460509d6ab7549bdeb784b0735b8a5bce48`; nothing was pushed. Recovery
  files are in [_preserved/aim-2026-12-01](_preserved/aim-2026-12-01/RECOVERY.md).
- The later historical handoff/study paths below exist on the archive branch.
  The adaptive core was selectively recovered with a documented reference
  audit. Do not restore the rest of the archive automatically.

## Archived Blowfish AIM research context

The following section describes the preserved research branch, not the current
main checkout. Its experiments and proposed next steps are historical context.


Start in [blowfish-aim-adult](blowfish-aim-adult/) and follow its
[repository instructions](blowfish-aim-adult/AGENTS.md). The separate
soft-voting strand lives in [blowfish-tabpe](blowfish-tabpe/DP-experiments/README.md).

**Read first:** the [2026-11-24 handoff](blowfish-aim-adult/docs/research/HANDOFF_2026-11-24.md).
It covers the current state, the evidence, and the proposed next question:
per-attribute accounting under a product policy.

### Theory that drives the design

Under the bounded Blowfish transform, reconstructed cell noise has covariance
proportional to the grounded policy-graph Laplacian. A query's noise variance
is its Dirichlet energy times the squared sensitivity. Standard DP charges its
squared norm instead. A query is cheaper under the policy only if it is smooth
along every policy edge.

- Cells, and anything crossed with a categorical attribute on a complete graph,
  get no discount.
- Ranges over ordered attributes with threshold graphs do. A 1-D interval
  costs about its two endpoints, and a rectangle costs about its perimeter
  rather than its area.

Before pre-registering a study, tabulate the predicted noise ratio of its
workload from the public graphs.

### Completed evidence

- **[Rectangle frontier](blowfish-aim-adult/experiment/studies/rectangle_frontier/RESULT.md)**
  (current). This uses the policy-comparison Adult policy, where all six
  ordered attributes have threshold graphs. The workload is rectangles over
  the 15 ordered pairs plus the 364 three-way cell tables. The sweep covered
  α ∈ {0, 0.5, 1}, ρ ∈ {0.0025, 0.01, 0.04}, and seeds 10–14, for 90 fits.
  - At α=1 and ρ=0.01, Blowfish's rectangle error was 0.55× standard DP's,
    with 5/5 seeds and a 95% interval below zero. It was 0.47× and 0.65× at
    the other budgets.
  - The advantage grows with rectangle area, to about 0.35× above 64 cells.
  - Three-way cell error was within 1% at ρ=0.01, and 5.5% lower for Blowfish
    at ρ=0.0025.
  - Raising α did not lower rectangle error in either arm, so the
    range-aware selection score failed its steering check. The gain comes
    from measurement noise and is already present at α=0.
- **[Workload frontier](blowfish-aim-adult/experiment/studies/workload_frontier/RESULT.md)**
  (stopped at 88/150). It crossed age intervals with categorical cells on
  complete graphs, so there was no discount to find. 1-D age range error was
  3–5× lower under Blowfish.
- **[Archive](blowfish-aim-adult/experiment/studies/archive/README.md).** The
  October–November graph-query, sensitivity-discount, and transformed-marginal
  studies tried to lower three-way cell error with cheap age queries. The
  objective did not match where the policy gives a discount, and none of them
  beat marginals-only Blowfish AIM.

### Where to continue

- The mixed score lives in
  [adaptive_aim.py](blowfish-aim-adult/experiment/mechanism/adaptive_aim.py)
  (`range_weight`), and the range view and separable penalty live in
  [mechanism/range_workload.py](blowfish-aim-adult/experiment/mechanism/range_workload.py).
  Metrics are in
  [evaluation/range_workload.py](blowfish-aim-adult/experiment/evaluation/range_workload.py).
- JAX runs in Ubuntu (WSL) because Windows blocks its native DLL. Use
  `tmp/graph-query-runtime/venv/bin/python` from the AIM repository root, and
  give every concurrent process its own JAX cache.
- **Open questions.**
  - Why does α=1 hurt both arms? It runs fewer rounds, and selection may
    concentrate on two-way range tables and lose three-way structure.
  - Does the rectangle result replicate on BRFSS Diabetes?
  - Do savings from cheap range measurements ever buy cell accuracy? Largely
    answered: no. See the allocation-ceiling follow-up in the rectangle
    RESULT.md.
- **Proposed next question.** Compare scalar and per-attribute (exposure)
  accounting under the same product policy, for AIM and MST. Start with a
  no-fit prediction of the budget it frees. This is the evaluation the
  professor's *Accounting for Secrets* draft needs. See the handoff.

<!-- postman-cli:installation:start -->
Postman CLI is installed on this device, and can be used for API Engineering work.
<!-- postman-cli:installation:end -->
