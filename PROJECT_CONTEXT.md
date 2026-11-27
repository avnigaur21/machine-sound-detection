# Project Context and Status

## Project goal

This project studies unsupervised anomalous sound detection using MERL's anomaly-score-normalization pipeline and Feature Exchange on **DCASE 2023 Task 2**. The active research extension adds three independently switchable objectives while preserving MERL feature extraction, representation learning, reference construction, and anomaly scoring.

## Implemented methods

1. **MERL + Feature Exchange**: the direct-ACT MERL baseline with Feature Exchange enabled.
2. **E2 reconstruction**: a 512 -> 128 -> 512 bottleneck decoder trained with embedding MSE.
3. **E3 attention unmixing**: 32-token source mixing and lightweight cross-attention recovery of two normal source embeddings.
4. **E4 similarity**: FFT/STFT projection agreement with a Barlow-Twins-style cross-correlation objective.
5. **Contrastive and statistical-contrastive modes**: retained from the earlier comparison implementation.

## Dataset and protocol

- Dataset: DCASE 2023 Task 2 only.
- Training/reference partitions: permitted normal `dev_train` and `eval_train` data used by the existing data module.
- Research evaluation: `dev_test`.
- `eval_test`: excluded from fitting, model selection, and research comparison.
- Training-time validation: disabled.
- Research seed: 42; ensemble size: 1.

## Active experiment status

The active configurations are `configs/research_extension/E2_gpu50.yaml`, `E3_gpu50.yaml`, and `E4_gpu50.yaml`. Each uses 50 epochs, batch size 256, eight data-loader workers, bf16 mixed precision, and the shared MERL + Feature Exchange pipeline.

GPU Slurm array `17779` completed successfully:

| Job | Experiment | Status | Runtime |
|---|---|---|---:|
| `17779_0` | E2 reconstruction | completed, exit 0 | 00:00:29 |
| `17779_1` | E3 attention unmixing | completed, exit 0 | 00:27:44 |
| `17779_2` | E4 similarity | completed, exit 0 | 00:27:51 |

Each run performs post-training prediction and metric generation on `dev_test`. The measured GPU CSVs have been copied into `results/research_extension_gpu50_E2/`, `results/research_extension_gpu50_E3/`, and `results/research_extension_gpu50_E4/`.

| Experiment | Source AUC | Source pAUC | Source aggregate | Target AUC | Target pAUC | Target aggregate | Mixed AUC | Mixed pAUC | Mixed aggregate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E2 reconstruction | 0.4748 | 0.5899 | 0.5261 | 0.7897 | 0.5985 | 0.6809 | 0.5931 | 0.5730 | 0.5862 |
| E3 attention unmixing | 0.5090 | 0.5789 | 0.5417 | 0.7977 | 0.5919 | 0.6795 | 0.6215 | 0.5699 | 0.6033 |
| E4 similarity | 0.5005 | 0.5985 | 0.5451 | 0.8125 | 0.6148 | 0.6999 | 0.6195 | 0.5920 | 0.6100 |

## Measured pilot results

The earlier five-epoch pilot comparison remains in the repository and is separate from the 50-epoch E2--E4 runs:

| Method | Harmonic AUC | Harmonic pAUC | Combined score |
|---|---:|---:|---:|
| MERL + Feature Exchange | 71.7 | 62.8 | 68.5 |
| Contrastive | 54.2 | 52.1 | 53.5 |
| Statistical contrastive | 52.4 | 51.2 | 52.0 |

These pilot metrics must not be presented as the 50-epoch extension metrics. Use the generated E2/E3/E4 CSVs for those results.

## Active files

- `main.py`, `lightning_module.py`, `representation_methods.py`, `network.py`, `dataset.py`, and `utils.py` contain the shared implementation.
- `research_objectives.py` contains the three extension modules.
- `configs/research_extension/` contains only the active GPU configurations.
- `hpc/research_gpu50.sbatch` is the active Slurm launcher.
- `docs/final_methodology.md` documents the mathematical design.
- `tests/` contains implementation and research-objective tests.
