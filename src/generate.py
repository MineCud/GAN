"""Generate anime avatars from a trained GAN checkpoint."""

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.generator import Generator
from src.utils import load_checkpoint, load_config, resolve_device, save_image_grid


@torch.no_grad()
def generate(
    checkpoint_path: Path,
    output_path: Path,
    num_images: int = 64,
    grid: int = 8,
    seed: Optional[int] = None,
    config_path: Optional[Path] = None,
) -> None:
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or load_config(config_path or PROJECT_ROOT / "config.yaml")

    device = resolve_device(config.get("device", "cuda"))
    latent_dim = config["latent_dim"]
    image_size = config["image_size"]

    generator = Generator(latent_dim, image_size).to(device)
    load_checkpoint(checkpoint_path, generator, device=device)
    generator.eval()

    noise = torch.randn(num_images, latent_dim, 1, 1, device=device)
    images = generator(noise)

    save_image_grid(images, output_path, nrow=grid)
    print(f"Saved {num_images} images to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate anime avatars")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "samples" / "generated.png",
        help="Output image path",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=64,
        help="Number of images to generate",
    )
    parser.add_argument(
        "--grid",
        type=int,
        default=8,
        help="Grid columns",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Config file (if not stored in checkpoint)",
    )
    args = parser.parse_args()

    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output

    generate(
        checkpoint,
        output,
        num_images=args.num_images,
        grid=args.grid,
        seed=args.seed,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
