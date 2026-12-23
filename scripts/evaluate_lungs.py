"""External lung-field evaluation at PSPNet output resolution."""

import argparse
import json

import cv2
import numpy as np

from scripts.montgomery import FOLDERS, REPO, REV, ROOT
from src.models.cxr import FILES, PROFILE, anatomy


def overlap(predicted, reference):
    if predicted.shape != reference.shape or not reference.any():
        raise ValueError("Missing or misaligned reference")
    intersection = np.count_nonzero(predicted & reference)
    total = np.count_nonzero(predicted) + np.count_nonzero(reference)
    return 2 * intersection / total, intersection / (total - intersection)


def score(name):
    image, left, right = [
        cv2.imread(str(ROOT / folder / name), 0) for folder in FOLDERS
    ]
    if any(a is None or not a.any() for a in (image, left, right)):
        raise ValueError(f"Missing image or mask for {name}")
    if image.shape != left.shape or image.shape != right.shape:
        raise ValueError(f"Mismatched sizes for {name}")
    # Montgomery mask names describe image sides. Evaluate both lungs together.
    reference = (
        cv2.resize(left | right, (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    )
    masks = anatomy(cv2.resize(image, (512, 512)))
    return overlap(masks["Left Lung"] | masks["Right Lung"], reference)


def evaluate(resume=False):
    names = json.loads((ROOT / "inventory.json").read_text())
    if len(names) != 138 or len(set(names)) != 138:
        raise ValueError("Incomplete inventory")
    rows = []
    for i, name in enumerate(names):
        checkpoint = ROOT / (name + ".scores.json")
        if not resume or not checkpoint.exists():
            result = score(name)
            temp = checkpoint.with_suffix(".tmp")
            temp.write_text(json.dumps(result))
            temp.replace(checkpoint)
        rows.append(json.loads(checkpoint.read_text()))
        if i % 5 == 0:
            print(i, rows[-1], flush=True)
    values = np.array(rows)
    if values.shape != (138, 2) or not np.all((0 <= values) & (values <= 1)):
        raise ValueError("Invalid checkpoint scores. Rerun without --resume.")
    idx = np.random.default_rng(42).integers(len(rows), size=(5000, len(rows)))
    intervals = np.percentile(values[idx].mean(axis=1), [2.5, 97.5], axis=0)
    result = {
        "dataset": REPO,
        "revision": REV,
        "weights": list(FILES.values())[1],
        "images": len(rows),
        "resolution": 512,
        "target": "Combined lungs",
        "bootstrap_samples": len(idx),
    }
    for i, key in enumerate(("dice", "iou")):
        result[key] = {"mean": values[:, i].mean(), "ci95": intervals[:, i].tolist()}
    path = PROFILE.with_name("lung_metrics.json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(path)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse scores from an interrupted run with unchanged model and data.",
    )
    evaluate(parser.parse_args().resume)
