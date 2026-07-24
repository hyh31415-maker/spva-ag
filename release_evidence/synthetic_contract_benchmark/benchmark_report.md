# Synthetic contract benchmark R1

This benchmark uses only generated data. It does not read real observations,
model checkpoints, formal-test values, E16 outputs, or E23 outputs.

Across 30 deterministic Monte Carlo replicates, the
row-random split placed a median of 600 components across
training and test roles, compared with 0 for the
component-safe split. Median one-nearest-neighbour test R2 was
0.957 under row-random splitting and -0.739
under component-safe splitting.

For the target-support mechanism, treating linearly interpolated cells as
dense truth produced a median centered-spectrum R2 of 0.995.
When the same predictions were compared with the synthetic dense oracle,
median centered-spectrum R2 was 0.879. Native-only
evaluation remains valid for the measured anchors but cannot convert the
unobserved between-anchor curve into observed evidence.

These results demonstrate failure mechanisms under the declared simulation.
They do not estimate the magnitude of metric inflation in the real CDOM
archive and are not used for model selection.
