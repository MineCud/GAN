"""Plot GAN training loss curves from saved history (for reports)."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, load_loss_history, plot_loss_curves


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GAN loss curves for reports")
    parser.add_argument(
        "--history",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "logs" / "loss_history.json",
        help="Path to loss_history.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "figures" / "loss_curve.png",
        help="Output image path",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="Config file (for loss_type label)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output image DPI (300 recommended for reports)",
    )
    args = parser.parse_args()

    history_path = args.history if args.history.is_absolute() else PROJECT_ROOT / args.history
    output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config

    history = load_loss_history(history_path)
    config = load_config(config_path)
    loss_type = config.get("loss_type", "dcgan")

    plot_loss_curves(history, output_path, loss_type=loss_type, dpi=args.dpi)
    combined = output_path.with_name(output_path.stem + "_combined" + output_path.suffix)
    print(f"Saved: {output_path}")
    print(f"Saved: {combined}")


if __name__ == "__main__":
    main()
