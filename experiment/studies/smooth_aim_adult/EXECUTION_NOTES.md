# Execution notes

The protocol and all fit-defining sources remained unchanged throughout the 60
Adult runs, as verified by the source/data hashes in every saved case.

- Public sensitivity/noise predictions were computed after writing the protocol
  and before the first full Adult fit. Small artificial-domain implementation
  checks ran before the Adult fits. No kernel, prior, policy or outcome changed
  in response to these predictions.
- Cases used four concurrent CPU slots and separate JAX caches. Once a method's
  full grid finished, its freed slot helped the slower vanilla controls under
  exclusive case locks. This scheduling change did not alter a case's settings
  or seed. The monitor connection reset once; the external fit processes
  continued and saved cases were not rerun.
- The four longer-fit checks reused verified saved noisy measurements; they did
  not collect new measurements or replace the fixed-iteration benchmark.
- The curvature mismatch diagnostic is exploratory and was not used for tuning.
- A reporting-key collision was corrected before publishing paired summaries.
  It did not affect any fit or numerical outcome.

The original protocol remains byte-for-byte intact for reproducibility.
