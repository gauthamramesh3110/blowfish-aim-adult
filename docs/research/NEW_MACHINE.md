# Continue on a new machine

## 1. Clone the research branch from GitHub

The user authorized publishing the research and archive branches on Dec6.
For a fresh machine, clone the active branch and create the local anchors:

```bash
git clone --config core.autocrlf=false --branch experiment/aim-attribute-accounting https://github.com/gauthamramesh3110/blowfish-aim-adult.git
cd blowfish-aim-adult
git branch --track main origin/main
git branch --track archive/aim-research-2026-12-01 origin/archive/aim-research-2026-12-01
python -B -m experiment.diagnostics.handoff_check
```

Use Python3.11+ and Git. Those commands require no JAX or other Python packages.
For an existing clone, fetch origin and switch to the research branch without
discarding local work; create the main/archive local branches only if missing.
The checker expects main48f304e and archive78ab146 as recorded below.

All active source, datasets, draft, pilot evidence, figures and PDF are on the
research branch; historical studies are on the archive branch. Ordinary clone
fetches both as remote-tracking branches. The extra local branch names are
needed by the preservation checks. Main is unchanged. Read root AGENTS.md and
HANDOFF_2026-12-06.md before starting work, then rebuild the runtime in section4.
The repository instructions are self-contained; no original chat or Codex
memory is needed. Special Codex checkpoint refs and raw recovery ZIPs are offline
forensic backups, not prerequisites for continuing active research.

## 2. Alternative: restore the offline recovery package

Copy the ENTIRE `aim-2026-12-06-transfer` folder from the original workspace's
`_preserved/` directory. It contains a full Git bundle, restore.py,
TRANSFER_MANIFEST.json, START_HERE.md, recovery ZIPs and verification reports.
The offline package captures the pre-publication handoff snapshot; GitHub main
alone is insufficient, but cloning the research branch above is sufficient.
This package covers AIM only, not sibling projects or runtime cache binaries.

Verify hashes and restore to a NEW, nonexisting target folder:

```bash
python restore.py --verify-only
python restore.py --target /path/to/workspace/blowfish-aim-adult
cd /path/to/workspace/blowfish-aim-adult
python -B -m experiment.diagnostics.handoff_check
```

The standalone restore helper needs only Python3.11+ and Git. It refuses to
replace an existing directory, verifies payload hashes and bundle integrity,
clones the active branch and restores the local main/archive branch names.
It does not set up or push to GitHub. The restored origin points to the local
bundle; deliberately change it later if remote access is needed.

Read root AGENTS.md and HANDOFF_2026-12-06.md before changing code. The repository
AGENTS is self-contained. An optional parent-instruction template is included;
copy it only if it fits the chosen workspace layout and existing instructions.

## 3. Check state before installing JAX

The read-only handoff checker verifies local branch anchors, both frozen source
fingerprints, dataset bytes, case ledgers, noisy checkpoints, source ZIPs,
figure/report provenance and archived instruction copies. It needs no NumPy,
JAX or network. It does not rerun model fitting or write historical results.
The transfer package records the exact final branch commit separately, avoiding
a self-referential commit hash in the handoff.

Frozen files retain explicit historical LF/CRLF bytes even on Linux. Respect
.gitattributes; do not normalize files or replace the CSVs with new downloads.
If a fingerprint fails, investigate checkout conversion or content drift rather
than updating the recorded hash to silence it. The source ZIPs retain originals.

Main must remain `48f304e3efcf0f77eb4266b1e43e0957420ede1b`.
The archive branch must remain `78ab1460509d6ab7549bdeb784b0735b8a5bce48`.
The active branch includes the Dec1 experiment checkpoint `cba4c9c` and the
Dec6 handoff/artifact checkpoint. No confirmation sweep has been launched.

## 4. Rebuild a fresh research environment

See [environment/README](../../environment/README.md) for Python3.14.4 and the
observed Linux CPU package snapshot. Use .venv-linux or another NEW venv;
the old `tmp/graph-query-runtime/venv` is not portable or required.
A CPU-only JAX environment suffices. Online package installation may be needed.
The bundle includes source, data, cases and checkpoints, not offline wheels.

Run the optional toy parity/cap/checkpoint checks in that environment:

```bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
 BLOWFISH_JAX_CACHE=/tmp/aim-handoff-new-machine \
 python -B -m experiment.diagnostics.handoff_check --integration
```

This wrapper does not overwrite frozen validation.json. New machine/kernel/
package metadata can differ from the historical pilot. The original runner
rejects resuming into an existing case manifest with a different environment;
do not remove that guard. Review existing pilot data read-only, and run future
experiments into a separately versioned/provenance-recorded output namespace.

## 5. Review the result before spending compute

Open `output/pdf/aim_attribute_accounting_simple_report.pdf` and the adaptive
PILOT.md. Review `figures/pilot_484021b8cb10/final_accuracy.png` under the study.
Only final errors were logged; privacy spending has round-by-round traces.
One seed showed ~21% lower error, not a confirmed result. Scalar is already
fully adaptive Blowfish AIM, not standard DP or the old ten-round mechanism.

Next: check proof/policy scope, then implement a provenance-aware primary-only
confirmation driver if desired. The current confirmation CLI runs all budgets
for a dataset, not just rho=.01. The fixed study's sweep remains on hold.
Do not launch experiments, restore old studies or publish solely because these
instructions contain example commands.

## What was preserved, and what was left behind?

- Full bundle: main, active and archived research branches with all ancestors.
- Active branch: both pilot studies, source ZIPs, checkpoints, figures, PDF,
  draft paper, instructions, environment snapshot and handoff verification code.
- Before-cleanup ZIP: all visible uncommitted files and instruction snapshots
  as they existed on Dec6, before any cleanup.
- Legacy recovery ZIP: Dec1 original worktree ZIP, raw manifests/index/patches,
  logs, old workspace guidance AND the original *.bundle files. The bundles
  also preserve a non-branch Codex checkpoint TREE, which is not a commit and
  cannot be checked with commit-ancestry tests. Ordinary clones restore the
  three branch names, not every special checkpoint ref. The old bundles remain
  independently recoverable by extracting the legacy ZIP.
- Kept locally, not transferred: old venv binary directories and JAX caches.
  They were ignored, not deleted. Rebuild them as needed.
- Untouched and out of scope: sibling blowfish-tabpe, parent dataset/research
  directories, external agent skills and machine-level configuration.
