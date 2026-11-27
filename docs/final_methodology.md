# MERL + Feature Exchange Research Extension

This extension keeps the existing MERL FFT/STFT branches, Feature Exchange loss,
AdaProj objective, reference-embedding construction, normalization, and DCASE
scoring pipeline. The added objectives are optional modules in `ASDsystem`.

## Objectives

### Original embedding reconstruction

The original 512-dimensional MERL embedding is passed through a 128-dimensional
bottleneck and decoded back to 512 dimensions:

`z -> Linear(512,128) -> LayerNorm -> GELU -> Linear(128,512) = z_hat`

The objective is `MSE(z_hat, stop_gradient(z))`. The bottleneck prevents a
full-width identity mapping and keeps the original MERL embedding available for
anomaly scoring.

### Attention-based unmixing

The 512-dimensional embedding is split into 32 tokens of width 16. A
For each normal-training pair, each sample is split into 32 tokens of width 16.
A fresh random token permutation and independent Bernoulli source choice are
used for every example. The mixed sequence therefore has no fixed odd/even
origin pattern. The separator receives only the two source token means as
low-rate identity context, not an origin mask or target embedding. Two
context-conditioned learned queries use four-head cross-attention to reconstruct
both 512-dimensional sources. A token MLP separator is used as a non-attention
diagnostic baseline.

The loss is:

`L_unmix = MSE(z_hat_A, stop_gradient(z_A)) + MSE(z_hat_B, stop_gradient(z_B))`

The random mixing is reproducible under the configured seed while changing
across samples. The retained information is the mixed token stream plus the two
pooled source summaries; the task is to reconstruct both complete source
embeddings. Source token membership is not revealed. Pairing uses only normal
training recordings and no anomaly labels.

### Representation similarity

The FFT and STFT embeddings from the same recording are projected separately to
128 dimensions. A Barlow-Twins-style cross-correlation objective drives the
corresponding diagonal toward one while penalizing off-diagonal correlation:

`L_sim = mean((diag(C)-1)^2) + 0.005 * mean(offdiag(C)^2)`

Batch normalization and cross-correlation constraints reduce collapse risk while
preserving branch-specific information.

The corrected E4 keeps this within-recording FFT/STFT loss as a reference and
adds an independently switchable cross-sample structural term. A one-step batch
roll supplies pairs, but only same-machine normal pairs contribute. The term
matches normalized token Gram matrices rather than raw embeddings and adds a
weak variance-floor penalty. It therefore expresses structural similarity while
preserving machine-specific feature diversity. Its weight is 0.005.

## Combined objective

`L_total = L_MERL+FeatEx + lambda_rec*L_rec + lambda_unmix*L_unmix + lambda_sim*L_sim`

The initial weights are configurable and conservative: reconstruction `0.1`,
unmixing `0.1`, and similarity `0.01`. Individual losses are logged separately.

## Experiment matrix

| Experiment | Feature Exchange | Reconstruction | Unmixing | Similarity |
|---|---:|---:|---:|---:|
| E0 | no | no | no | no |
| E1 | yes | no | no | no |
| E2 | yes | yes | no | no |
| E3 | yes | no | yes | no |
| E4 | yes | no | no | yes |
| E5 | yes | yes | yes | yes |

Configurations are in `configs/research_extension/`. The corrected comparison
uses 50 epochs, seed 42, one ensemble member, batch size 256, and evaluates only `dev_test`; the
`eval_test` partition is excluded from fitting and comparison.
