"""Export TensorBoard training/validation loss curves to PNG files.

Usage:
    python scripts/plot_training_losses.py --log-root logs --output-dir results/loss_plots
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser()
    parser.add_argument("--log-root", type=Path, default=Path("logs"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/loss_plots"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    for event_file in sorted(args.log_root.rglob("events.out.tfevents.*")):
        accumulator = EventAccumulator(str(event_file))
        accumulator.Reload()
        scalar_tags = accumulator.Tags().get("scalars", [])
        tags = [tag for tag in ("loss", "train_contrastive_loss", "val_loss") if tag in scalar_tags]
        if not tags:
            continue
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for tag in tags:
            values = accumulator.Scalars(tag)
            axis.plot([item.step for item in values], [item.value for item in values], label=tag)
        axis.set_xlabel("training step")
        axis.set_ylabel("loss")
        axis.set_title(event_file.parent.name)
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()
        # Include the experiment directory because every Lightning run commonly
        # contains a ``version_0`` directory.  Using only the version name would
        # silently overwrite plots from different experiments.
        experiment_name = event_file.parent.parent.name
        output = args.output_dir / f"{experiment_name}_{event_file.parent.name}_loss.png"
        figure.savefig(output, dpi=160)
        plt.close(figure)
        print(output)


if __name__ == "__main__":
    main()
