# Research preservation checkpoint - 2026-12-01

This branch preserves the research work accumulated after main commit
`48f304e3efcf0f77eb4266b1e43e0957420ede1b` (Update report and presentation
with revised findings and recommendations). It is a preservation snapshot,
not a claim that every archived experiment or proposed method is validated.

## Preserved here

- All five pre-existing tracked modifications.
- All 1,067 untracked research files, including study code, raw results,
  analyses, source archives, papers, research notes, presentations and renders.
- The full Adult smoothing study, including 60 saved models and 60 synthetic
  dataset files, its protocol, negative results and artifact audits.
- Temporary non-runtime research files were retained rather than discarded.

## Additional recovery files

The sibling directory `../_preserved/aim-2026-12-01/` contains a byte-preserving
ZIP of the 1,173 original tracked and research files, their SHA-256 manifest,
the original tracked diff and index, the original workspace AGENTS.md,
and Git bundles. The final recovery record identifies this branch's commit.

142,436 runtime/cache/environment entries were inventoried and left in place
in the original checkout; they are not committed to this branch. Local Git
exclude rules keep these generated files out of status on both branches.
No files were intentionally deleted as part of this preservation. Switching
to main removes branch-only research files from that checkout; recover them
from this branch or the verified ZIP.

## Stop point requested by the user

After preserving this work, return the original checkout to main at the
commit above and review that baseline before implementing any new experiment.
Do not cherry-pick the later adaptive-AIM or study changes onto main.
No new accounting experiment is included in this checkpoint.

The proposed future comparison is scalar versus per-attribute accounting
under the same explicitly documented product policy. Before proceeding,
review the baseline's neighboring-data definition with the user: Cartesian
product edges change one attribute at a time, which is an additional
relaxation beyond restricting age replacements. Existing trace-based budget
headroom is not evidence of improved end-to-end accuracy.
