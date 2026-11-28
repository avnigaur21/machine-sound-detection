<!--
Copyright (C) 2025 Mitsubishi Electric Research Laboratories (MERL)

SPDX-License-Identifier: AGPL-3.0-or-later
-->
# MERL anomalous sound detection with Feature Exchange

This repository implements unsupervised anomalous sound detection using the MERL representation-learning and anomaly-score-normalization pipeline on **DCASE 2023 Task 2**. The research extension keeps MERL's FFT/STFT branches, Feature Exchange objective, reference construction, score normalization, and official metric calculation. It adds three independently switchable objectives:

1. Original embedding reconstruction (E2).
2. Attention-based feature mixing and unmixing (E3).
3. Representation similarity learning (E4).

The original GPU E2--E4 artifacts are preserved as legacy results. A corrected,
strictly comparable 50-epoch E0--E4 rerun is also preserved under the `v2`
directories. In addition, leakage-safe early-stopping runs were executed on
the HPC using the seven-method launcher. E0--E4 completed and were copied into
this repository with their CSVs, manifests, checkpoints, TensorBoard event
files, and generated loss plots. E5 and E6 were started but were repeatedly
preempted by Slurm before producing final evaluation CSVs; their partial logs
are preserved and they are not reported as completed experiments.

## What is implemented

### MERL + Feature Exchange foundation

```text
audio -> MERL FFT/STFT features -> MERL representation network
      -> Feature Exchange -> reference embeddings -> anomaly scores
```

`direct-act` is the MERL representation mode used by the research extension. Feature Exchange is enabled with `model.feature_exchange_enabled: true`. The original MERL anomaly-scoring path remains available, including ratio, difference, and LOF-style score normalization.

### E2: original embedding reconstruction

The 512-dimensional MERL embedding is passed through a constrained bottleneck and decoded back to 512 dimensions:

```text
512 -> 128 bottleneck -> 512 reconstruction
```

The loss is mean squared error between the original embedding and its reconstruction. The 128-dimensional bottleneck prevents an unconstrained full-width identity mapping. The original embedding is still retained for MERL anomaly scoring. E2 uses `reconstruction_weight: 0.1`.

### E3: attention-based mixing and unmixing

The 512-dimensional embedding is represented as 32 tokens of width 16. A deterministic pairing of normal training examples interleaves token positions from two sources. A lightweight multi-head cross-attention separator uses source-specific learned queries to reconstruct both original source embeddings.

```text
L_unmix = MSE(z_hat_A, z_A) + MSE(z_hat_B, z_B)
```

Each normal-training pair is tokenized into 32 tokens of width 16. For every
sample, a fresh random permutation is drawn and each mixed token is selected
from source A or B by a fresh Bernoulli choice. The separator receives only two
pooled source summaries as low-rate identity context; it receives neither the
token-origin mask nor the source reconstruction targets. Thus fixed odd/even
positions cannot solve the task. A token MLP separator is retained as the
non-attention diagnostic baseline. E3 uses `unmixing_weight: 0.1` and
`unmixing_num_tokens: 32`.

### E4: representation similarity

The FFT and STFT representations from the same recording are projected into a
common 128-dimensional space. This existing Barlow-Twins-style loss is the
within-sample reference. The corrected E4 additionally compares token Gram
matrices for a rolled pair of normal samples, restricted to same-machine pairs,
with a small variance-floor penalty. It compares structure rather than raw
values, preserves diversity, and does not pull unrelated machines together.
The cross-sample term is independently configurable and uses weight `0.005`;
the within-sample reference uses `similarity_weight: 0.01`.

### Shared objective

```text
L_total = L_MERL+FeatEx
        + lambda_rec   * L_rec
        + lambda_unmix * L_unmix
        + lambda_sim   * L_sim
```

Each objective is disabled unless its configuration flag is enabled. The individual losses are logged separately, and the original MERL embedding and scoring mechanism remain intact.

## Dataset and evaluation protocol

All active research configurations use the existing **DCASE2023 Task 2** dataset at `./DCASE2023_dataset/`.

- Training/reference data: permitted normal `dev_train` and `eval_train` partitions used by the existing MERL data module.
- Research evaluation: `dev_test`.
- `eval_test`: intentionally excluded from fitting, model selection, and the research comparison.
- Training-time validation: a deterministic 10% recording-level split of normal
  training data only. Early stopping monitors the sample-weighted epoch-level
  validation loss with patience 5 and `min_delta=0.0001`; `dev_test` labels are
  never used for checkpoint selection.
- Seed: 42; ensemble size: 1.
- Metrics: official DCASE definitions, including AUC and pAUC.

After training, `main.py` predicts on `dev_test` and writes timestamped metric CSV files. It does not use `eval_test` for the research-extension runs.

## Corrected GPU experiments

| Experiment | Added objective | Epochs | Batch size | Precision | Config |
|---|---|---:|---:|---|---|
| E0 | Original MERL | 50 | 256 | bf16-mixed | `configs/research_extension/E0_gpu50.yaml` |
| E1 | MERL + Feature Exchange | 50 | 256 | bf16-mixed | `configs/research_extension/E1_gpu50.yaml` |
| E2 | Original reconstruction | 50 | 256 | bf16-mixed | `configs/research_extension/E2_gpu50.yaml` |
| E3 | Attention unmixing | 50 | 256 | bf16-mixed | `configs/research_extension/E3_gpu50.yaml` |
| E4 | Within- and cross-sample similarity | 50 | 256 | bf16-mixed | `configs/research_extension/E4_gpu50.yaml` |

They are launched one at a time by `hpc/research_gpu50.sbatch`. The launcher
requests a `2g.48gb` GPU slice, 32 CPUs, 64 GB RAM, and resumable checkpoints.
The corrected array was job `17873` and all five tasks completed successfully. The
previous E2 runtime of 29 seconds is not accepted as a valid training runtime:
the checkpoint logic could reuse an existing checkpoint. The corrected configs
set `force_retrain: true` and write separate `v2` artifacts.

| GPU job | Status | Runtime | Node |
|---|---|---:|---|
| `17779_0` (E2) | completed, exit 0 | 00:00:29 | `cn02` |
| `17779_1` (E3) | completed, exit 0 | 00:27:44 | `cn02` |
| `17779_2` (E4) | completed, exit 0 | 00:27:51 | `cn02` |

The following table is retained for provenance only. It is not the final
corrected comparison because it lacks E0/E1 and used the now-corrected E3/E4
implementations.

### 50-epoch GPU results

The CSV reports official DCASE harmonic metrics for source, target, and mixed domains. `hmean_all` is the combined official aggregate for that domain.

| Experiment | Source AUC | Source pAUC | Source aggregate | Target AUC | Target pAUC | Target aggregate | Mixed AUC | Mixed pAUC | Mixed aggregate | Inference runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E2 reconstruction (legacy) | 0.4748 | 0.5899 | 0.5261 | 0.7897 | 0.5985 | 0.6809 | 0.5931 | 0.5730 | 0.5862 | 15.52 s |
| E3 attention unmixing (legacy) | 0.5090 | 0.5789 | 0.5417 | 0.7977 | 0.5919 | 0.6795 | 0.6215 | 0.5699 | 0.6033 | 1655.73 s |
| E4 similarity (legacy) | 0.5005 | 0.5985 | 0.5451 | 0.8125 | 0.6148 | 0.6999 | 0.6195 | 0.5920 | 0.6100 | 1656.22 s |

These legacy values are retained for provenance only. The corrected comparison
below is the one to use for research conclusions.

### Corrected E0--E4 GPU results

Verified DCASE2023 `dev_test` results from Slurm array `17873`:

| Experiment | Source aggregate | Target aggregate | Mixed aggregate | Training | Inference | Total job | Δ mixed vs E1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 Original MERL | 0.5220 | 0.6311 | 0.5713 | 1007.32 s | 7.43 s | 1014.75 s | -0.0386 (-6.33%) |
| E1 MERL + Feature Exchange | 0.5484 | 0.6819 | 0.6099 | 1258.69 s | 7.84 s | 1266.53 s | reference |
| E2 Reconstruction | 0.5101 | 0.6901 | 0.5787 | 1638.30 s | 8.22 s | 1646.52 s | -0.0312 (-5.12%) |
| E3 Attention unmixing | 0.5729 | 0.6913 | 0.6282 | 1640.44 s | 8.14 s | 1648.58 s | +0.0183 (+3.00%) |
| E4 Similarity | 0.5849 | 0.6721 | 0.6333 | 1638.27 s | 8.06 s | 1646.33 s | +0.0234 (+3.83%) |

The complete CSVs are stored in `results/research_extension_gpu50_v2_E0/`
through `results/research_extension_gpu50_v2_E4/`.

## Early-stopping experiments and copied artifacts

The early-stopping configurations are:

| Experiment | Configuration | Status | Output directory |
|---|---|---|---|
| E0 | Original MERL | completed | `results/all_early_E0/` |
| E1 | MERL + Feature Exchange | completed | `results/all_early_E1/` |
| E2 | + original embedding reconstruction | completed | `results/all_early_E2/` |
| E3 | + attention-based unmixing | completed | `results/all_early_E3/` |
| E4 | + within/cross-sample similarity | completed | `results/all_early_E4/` |
| E5 | MERL + contrastive learning | interrupted by Slurm preemption; no final CSV | `logs/` only |
| E6 | MERL + statistical clustering/contrastive objective | interrupted by Slurm preemption; no final CSV | `logs/` only |

The completed early-stopping comparison uses DCASE2023 Task 2, seed 42,
ensemble size 1, batch size 256, bf16 mixed precision, and the same
development evaluation protocol. Values below are measured CSV outputs, not
estimates. The aggregate columns are the official harmonic aggregates emitted
by the project for source, target, and mixed domains.

| Experiment | Source aggregate | Target aggregate | Mixed aggregate | Training | Inference | Total |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 0.6151 | 0.6485 | 0.6417 | 409.75 s | 7.57 s | 417.33 s |
| E1 | 0.6217 | 0.6967 | 0.6731 | 503.38 s | 6.75 s | 510.13 s |
| E2 | 0.6030 | 0.6741 | 0.6473 | 765.35 s | 7.55 s | 772.90 s |
| E3 | 0.6311 | 0.7033 | 0.6766 | 626.25 s | 13.21 s | 639.47 s |
| E4 | 0.6250 | 0.6747 | 0.6535 | 857.95 s | 7.49 s | 865.44 s |

The corresponding result CSV, configuration snapshot, and run manifest are in
each `results/all_early_E*/` directory. Checkpoints are in
`models/all_early_E0/` through `models/all_early_E4/`. TensorBoard event files
are under `logs/DCASE2023_all_early_*`, and loss figures generated from those
events are under `results/loss_plots/`. The raw Slurm stdout/stderr and partial
E5/E6 logs are retained under `logs/`.

E5 had reached epoch 5/6 before preemption, with best validation loss 0.467,
but had not met the patience-5 stopping rule. E6 reached epoch 8 in a later
retry, with best validation loss 4.444, before another preemption. Neither
partial run has a final anomaly-scoring CSV, so neither is included in the
completed-method comparison or used to claim a best AUC.

## Measured pilot results

The repository also contains the measured five-epoch comparison from the original MERL/Feature Exchange, contrastive, and statistical-contrastive pilot runs. These are separate from the completed 50-epoch E2--E4 GPU extension runs:

| Method | Harmonic AUC | Harmonic pAUC | Combined score |
|---|---:|---:|---:|
| MERL + Feature Exchange (`direct-act`) | 71.7 | 62.8 | 68.5 |
| Contrastive | 54.2 | 52.1 | 53.5 |
| Statistical contrastive | 52.4 | 51.2 | 52.0 |

These values are measured pilot results from a separate five-epoch comparison. They are not the 50-epoch E2/E3/E4 results above.

## Running locally or on Slurm

Install the dependencies in `requirements.txt`, place DCASE2023 Task 2 at the configured dataset path, and run one active configuration with:

```bash
python main.py --conf-path configs/research_extension/E2_gpu50.yaml
python main.py --conf-path configs/research_extension/E3_gpu50.yaml
python main.py --conf-path configs/research_extension/E4_gpu50.yaml
```

For HPC, submit the active launcher from a compute-capable workflow:

```bash
sbatch hpc/research_gpu50.sbatch
```

The leakage-safe early-stopping launcher is:

```bash
sbatch hpc/research_all_early.sbatch
```

It uses a normal-only validation split and saves the best validation-loss
checkpoint before final scoring. Do not treat an interrupted E5/E6 log as a
completed result.

Do not run long training jobs on a Slurm login node. The GPU launcher uses mixed precision, larger batches, multiple data-loader workers, checkpointing, and the existing cached/preprocessed data path to reduce runtime without changing the research objectives or anomaly-scoring protocol.

## Repository map

- `main.py`: training, prediction, scoring, and CSV result generation.
- `lightning_module.py`: MERL training module and objective integration.
- `representation_methods.py`: MERL representations and Feature Exchange.
- `research_objectives.py`: reconstruction, attention unmixing, and similarity modules.
- `network.py`: representation and scoring networks.
- `dataset.py`: DCASE data loading and partition handling.
- `configs/research_extension/`: active E0--E4 GPU configurations.
- `hpc/research_gpu50.sbatch`: active 50-epoch GPU launcher.
- `hpc/research_all_early.sbatch`: seven-method early-stopping launcher.
- `hpc/research_all_early_remaining.sbatch`: retry launcher for E3--E6.
- `tests/`: implementation and research-objective tests.
- `docs/final_methodology.md`: mathematical and architectural methodology.
- `results/`: measured CSVs, loss plots, and the research report.

## Tests

```bash
pytest -q
```

The research tests cover objective forward passes, gradients, attention output shapes, objective switching, combined loss behavior, and data-protocol guards.

## License and attribution

This project retains the upstream MERL attribution and AGPL-3.0-or-later license. The `beats/` directory is distributed under its included MIT license. Please cite the MERL papers listed in the original project when using this code.
