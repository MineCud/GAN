"""Clean anime face dataset: rule filters + optional face detection crop."""

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

CASCADE_URL = (
    "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/"
    "lbpcascade_animeface.xml"
)


def load_config(config_path: Path) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_cascade(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cascade_path = cache_dir / "lbpcascade_animeface.xml"
    if cascade_path.exists() and cascade_path.stat().st_size > 1000:
        return cascade_path
    print(f"Downloading anime face cascade to {cascade_path} ...")
    urllib.request.urlretrieve(CASCADE_URL, cascade_path)
    return cascade_path


def pil_to_gray_array(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("L"), dtype=np.float32)


def compute_blur_score(gray: np.ndarray) -> float:
    try:
        import cv2

        gray_u8 = gray.astype(np.uint8)
        return float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    except ImportError:
        gy, gx = np.gradient(gray)
        return float(np.var(gx) + np.var(gy))


def rule_filter_stats(
    img: Image.Image,
    min_std: float,
    min_blur: float,
    max_aspect: float,
) -> Tuple[bool, str]:
    w, h = img.size
    if min(w, h) < 32:
        return False, "too_small"

    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > max_aspect:
        return False, "bad_aspect"

    gray = pil_to_gray_array(img)
    mean = float(gray.mean())
    std = float(gray.std())
    if mean < 15 or mean > 240:
        return False, "bad_brightness"
    if std < min_std:
        return False, "low_contrast"

    blur = compute_blur_score(gray)
    if blur < min_blur:
        return False, "too_blurry"

    return True, "ok"


def detect_largest_face(
    img: Image.Image,
    cascade,
) -> Optional[Tuple[int, int, int, int]]:
    import cv2

    gray = np.array(img.convert("L"))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(20, 20),
    )
    if len(faces) == 0:
        return None
    if len(faces) == 1:
        x, y, fw, fh = faces[0]
        return int(x), int(y), int(fw), int(fh)

    areas = [fw * fh for (_, _, fw, fh) in faces]
    idx = int(np.argmax(areas))
    x, y, fw, fh = faces[idx]
    return int(x), int(y), int(fw), int(fh)


def face_metrics(
    box: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> Tuple[float, float]:
    x, y, fw, fh = box
    face_area = fw * fh
    img_area = img_w * img_h
    area_ratio = face_area / max(img_area, 1)

    face_cx = x + fw / 2
    face_cy = y + fh / 2
    img_cx = img_w / 2
    img_cy = img_h / 2
    offset = max(
        abs(face_cx - img_cx) / img_w,
        abs(face_cy - img_cy) / img_h,
    )
    return area_ratio, offset


def crop_face_square(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    padding: float,
) -> Image.Image:
    x, y, fw, fh = box
    cx = x + fw / 2
    cy = y + fh / 2
    side = max(fw, fh) * padding
    half = side / 2

    left = int(round(cx - half))
    top = int(round(cy - half))
    right = int(round(cx + half))
    bottom = int(round(cy + half))

    w, h = img.size
    left = max(0, left)
    top = max(0, top)
    right = min(w, right)
    bottom = min(h, bottom)

    cropped = img.crop((left, top, right, bottom))
    side = min(cropped.size)
    cw, ch = cropped.size
    cl = (cw - side) // 2
    ct = (ch - side) // 2
    return cropped.crop((cl, ct, cl + side, ct + side))


def center_crop_square(image: Image.Image) -> Image.Image:
    w, h = image.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def clean_dataset(
    input_dir: Path,
    output_dir: Path,
    image_size: int = 64,
    use_face_detect: bool = True,
    min_face_ratio: float = 0.15,
    max_center_offset: float = 0.25,
    face_padding: float = 1.4,
    min_std: float = 15.0,
    min_blur: float = 40.0,
    max_aspect: float = 1.6,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in extensions)
    if not files:
        raise FileNotFoundError(f"No images found in {input_dir}")

    if limit is not None:
        files = files[:limit]

    cascade = None
    if use_face_detect:
        try:
            import cv2

            project_root = Path(__file__).resolve().parent.parent
            cascade_path = download_cascade(project_root / "data" / ".cache")
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if cascade.empty():
                raise RuntimeError("Failed to load anime face cascade")
            print("Anime face detection enabled.")
        except ImportError:
            print("opencv-python not installed, falling back to center crop only.")
            use_face_detect = False

    stats = {
        "total": len(files),
        "saved": 0,
        "skipped_existing": 0,
        "rejected": 0,
        "reasons": {},
    }

    def reject(reason: str) -> None:
        stats["rejected"] += 1
        stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1

    for src in tqdm(files, desc="Cleaning"):
        dst = output_dir / f"{src.stem}.png"
        if dst.exists():
            stats["skipped_existing"] += 1
            stats["saved"] += 1
            continue

        try:
            with Image.open(src) as img:
                img = img.convert("RGB")
                ok, reason = rule_filter_stats(img, min_std, min_blur, max_aspect)
                if not ok:
                    reject(reason)
                    continue

                if use_face_detect and cascade is not None:
                    box = detect_largest_face(img, cascade)
                    if box is None:
                        reject("no_face")
                        continue
                    area_ratio, center_offset = face_metrics(box, img.width, img.height)
                    if area_ratio < min_face_ratio:
                        reject("face_too_small")
                        continue
                    if center_offset > max_center_offset:
                        reject("face_off_center")
                        continue
                    img = crop_face_square(img, box, face_padding)
                else:
                    img = center_crop_square(img)

                img = img.resize((image_size, image_size), Image.LANCZOS)
                img.save(dst)
                stats["saved"] += 1
        except Exception:
            reject("error")

    report_path = output_dir / "clean_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"Saved {stats['saved']} images -> {output_dir}")
    print(f"Rejected {stats['rejected']} images")
    if stats["reasons"]:
        print("Rejection reasons:", stats["reasons"])
    print(f"Report: {report_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean anime face dataset")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config_wgan.yaml"),
        help="Config file for image_size and paths",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input directory (default: data/raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: data/processed_clean)",
    )
    parser.add_argument(
        "--no-face-detect",
        action="store_true",
        help="Only use rule filters + center crop",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N images (for testing)",
    )
    parser.add_argument(
        "--min-face-ratio",
        type=float,
        default=0.15,
        help="Min face bbox area / image area",
    )
    parser.add_argument(
        "--max-center-offset",
        type=float,
        default=0.25,
        help="Max face center offset from image center (0-1)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config_path = args.config if args.config.is_absolute() else project_root / args.config
    config = load_config(config_path)

    input_dir = args.input or Path(config.get("data_raw", "data/raw"))
    output_dir = args.output or Path(config.get("data_processed_clean", "data/processed_clean"))
    if not input_dir.is_absolute():
        input_dir = project_root / input_dir
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    clean_dataset(
        input_dir,
        output_dir,
        image_size=config.get("image_size", 64),
        use_face_detect=not args.no_face_detect,
        min_face_ratio=args.min_face_ratio,
        max_center_offset=args.max_center_offset,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
