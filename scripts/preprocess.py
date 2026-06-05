"""Preprocess raw anime images: filter, center-crop, resize."""

import argparse
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm


def center_crop_square(image: Image.Image) -> Image.Image:
    w, h = image.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def preprocess(
    raw_dir: Path,
    output_dir: Path,
    image_size: int = 64,
    min_size: int = 64,
) -> int:
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    raw_files = sorted(
        p for p in raw_dir.iterdir() if p.suffix.lower() in extensions
    )

    if not raw_files:
        raise FileNotFoundError(
            f"No images found in {raw_dir}. Run scripts/download_data.py first."
        )

    saved = 0
    skipped = 0

    for src in tqdm(raw_files, desc="Preprocessing"):
        dst = output_dir / f"{src.stem}.png"
        if dst.exists():
            saved += 1
            continue

        try:
            with Image.open(src) as img:
                img = img.convert("RGB")
                w, h = img.size
                if w < min_size or h < min_size:
                    skipped += 1
                    continue
                img = center_crop_square(img)
                img = img.resize((image_size, image_size), Image.LANCZOS)
                img.save(dst)
                saved += 1
        except Exception as exc:
            print(f"Skipping {src.name}: {exc}")
            skipped += 1

    print(f"Processed {saved} images -> {output_dir}")
    if skipped:
        print(f"Skipped {skipped} images (too small or corrupted)")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess anime face images")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config file",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Raw images directory (overrides config)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Processed output directory (overrides config)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config_path = args.config if args.config.is_absolute() else project_root / args.config

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw_dir = args.raw or Path(config["data_raw"])
    output_dir = args.output or Path(config["data_processed"])
    image_size = config.get("image_size", 64)

    if not raw_dir.is_absolute():
        raw_dir = project_root / raw_dir
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    preprocess(raw_dir, output_dir, image_size=image_size)


if __name__ == "__main__":
    main()
