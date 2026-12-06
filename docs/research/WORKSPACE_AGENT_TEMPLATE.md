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

## Current research entry point (2026-12-06)

Work in [blowfish-aim-adult](blowfish-aim-adult/). Read its
[AGENTS.md](blowfish-aim-adult/AGENTS.md), the
[current handoff](blowfish-aim-adult/docs/research/HANDOFF_2026-12-06.md), and
[new-machine guide](blowfish-aim-adult/docs/research/NEW_MACHINE.md).

- Active branch: `experiment/aim-attribute-accounting`. Main stays at 48f304e;
  the user authorized GitHub publication of the research and archive branches.
  Current result is a one-seed adaptive accounting pilot.
- Both arms use a Cartesian one-field Blowfish policy. This is not whole-record
  DP. Attribute budgeting and general exposure accounting are already in the
  Accounting for Secrets draft; the pilot is an application, not full BF-AIM.
- Frozen fixed and adaptive studies, archived research and all deliverables
  must remain intact. Do not launch confirmation sweeps during setup.
- Older instructions are exact snapshots under the repository's
  `docs/archive/instructions/`; they are historical, not active guidance.
- Continue by cloning GitHub branch `experiment/aim-attribute-accounting` and
  following the repository's NEW_MACHINE.md. The offline package under
  `_preserved/aim-2026-12-06-transfer/` remains a separate forensic backup.
- The sibling soft-voting project is separate and untouched. Do not apply
  AIM cleanup or migrations to it automatically.

<!-- postman-cli:installation:start -->
Postman CLI availability is machine-specific. It is optional and not required for this research; verify it locally before API work.
<!-- postman-cli:installation:end -->
