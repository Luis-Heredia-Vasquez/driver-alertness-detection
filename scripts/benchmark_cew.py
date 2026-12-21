#!/usr/bin/env python
"""
Benchmark the eye-closed rule on the CEW dataset (Closed Eyes in the Wild).

CEW has 1,192 faces with both eyes closed and 1,231 faces with eyes open,
taken from the internet (the open faces come from LFW). This script runs the
same MediaPipe FaceMesh + EAR code the dashboard uses on every image and
reports how well "average EAR below a threshold" separates the two classes.

Download "dataset_B_FacialImages" (100 x 100 faces) from
https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html
and unpack it so that data/CEW/dataset_B_FacialImages/{OpenFace,ClosedFace} exist.

Usage:
    python scripts/benchmark_cew.py --data-dir data/CEW/dataset_B_FacialImages
"""
import csv
import json
import sys
import time
from pathlib import Path

import click
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.landmark_extractor import FrameProcessor  # noqa: E402
from src.utils.benchmark import (  # noqa: E402
    binary_metrics, classify_closed, cross_validated_threshold, roc_auc,
)

# The dashboard's EAR threshold before calibration (static/js/alert_logic.js)
DASHBOARD_DEFAULT_EAR = 0.18
# Other fixed thresholds to show how sensitive the result is to the choice
SWEEP = (0.15, 0.18, 0.20, 0.22, 0.25)

CLASSES = {"OpenFace": 0, "ClosedFace": 1}


def prepare(image: np.ndarray, scale: int, pad: float) -> np.ndarray:
    """Upscale the small CEW crop and add a border so FaceMesh sees a whole face."""
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if pad > 0:
        p = int(image.shape[0] * pad)
        image = cv2.copyMakeBorder(image, p, p, p, p, cv2.BORDER_REPLICATE)
    return image


def extract(data_dir: Path, scale: int, pad: float):
    processor = FrameProcessor(static_image_mode=True, max_num_faces=1)
    rows = []
    for folder, label in CLASSES.items():
        files = sorted((data_dir / folder).glob("*.jpg"))
        if not files:
            raise click.ClickException(f"No .jpg files in {data_dir / folder}")
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                continue
            start = time.perf_counter()
            features = processor.process(prepare(image, scale, pad))
            elapsed_ms = (time.perf_counter() - start) * 1000
            rows.append({
                "file": f"{folder}/{path.name}",
                "label": label,
                "face_detected": int(features.face_detected),
                "ear_left": round(features.ear_left, 5),
                "ear_right": round(features.ear_right, 5),
                "ear": round((features.ear_left + features.ear_right) / 2, 5),
                "ms": round(elapsed_ms, 2),
            })
    return rows


def rounded(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def plot(labels, ears, output_dir: Path, tuned: float):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        click.echo("matplotlib not installed, skipping plots")
        return

    labels = np.asarray(labels)
    ears = np.asarray(ears)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 0.45, 46)
    ax.hist(ears[labels == 0], bins=bins, alpha=0.6, label="Eyes open", color="#2b7bba")
    ax.hist(ears[labels == 1], bins=bins, alpha=0.6, label="Eyes closed", color="#d95f02")
    ax.axvline(DASHBOARD_DEFAULT_EAR, color="black", linestyle="--", linewidth=1,
               label=f"Dashboard default ({DASHBOARD_DEFAULT_EAR})")
    ax.axvline(tuned, color="gray", linestyle=":", linewidth=1.5, label=f"Best on CEW ({tuned:.3f})")
    ax.set_xlabel("Average eye aspect ratio (EAR)")
    ax.set_ylabel("Images")
    ax.set_title("EAR on CEW: open vs closed eyes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "ear_histogram.png", dpi=120)
    plt.close(fig)

    thresholds = np.linspace(0, 0.5, 501)
    tpr = [np.mean(ears[labels == 1] < t) for t in thresholds]
    fpr = [np.mean(ears[labels == 0] < t) for t in thresholds]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(fpr, tpr, color="#d95f02")
    ax.plot([0, 1], [0, 1], color="lightgray", linestyle="--")
    ax.set_xlabel("False positive rate (open eyes called closed)")
    ax.set_ylabel("True positive rate (closed eyes caught)")
    ax.set_title(f"ROC, AUC = {roc_auc(labels, ears):.3f}")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=120)
    plt.close(fig)


@click.command()
@click.option("--data-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=Path("data/CEW/dataset_B_FacialImages"), show_default=True)
@click.option("--output-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("results/cew"), show_default=True)
@click.option("--scale", default=3, show_default=True, help="Upscale factor for the 100 x 100 crops")
@click.option("--pad", default=0.25, show_default=True, help="Border added on each side, as a fraction of size")
@click.option("--folds", default=5, show_default=True)
@click.option("--save-csv/--no-save-csv", default=False,
              help="Also write the per-image EAR values (not committed, CEW may not be redistributed)")
def main(data_dir, output_dir, scale, pad, folds, save_csv):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = extract(data_dir, scale, pad)

    if save_csv:
        with open(output_dir / "per_image.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    labels_all = np.array([r["label"] for r in rows])
    detected = np.array([r["face_detected"] for r in rows], dtype=bool)
    ears_all = np.array([r["ear"] for r in rows])
    labels, ears = labels_all[detected], ears_all[detected]

    cv = cross_validated_threshold(labels, ears, folds=folds)
    tuned = float(np.median(cv["fold_thresholds"]))

    # End to end: an image with no face found counts as "not closed",
    # which is what the dashboard does (it shows "searching", not an alarm).
    def end_to_end(threshold):
        predictions = np.where(detected, classify_closed(ears_all, threshold), 0)
        return rounded(binary_metrics(labels_all, predictions))

    summary = {
        "dataset": "CEW dataset_B_FacialImages (Song et al., Pattern Recognition 2014)",
        "images": {"open": int(np.sum(labels_all == 0)), "closed": int(np.sum(labels_all == 1))},
        "face_detection_rate": {
            "open": round(float(detected[labels_all == 0].mean()), 4),
            "closed": round(float(detected[labels_all == 1].mean()), 4),
        },
        "ear_median": {
            "open": round(float(np.median(ears[labels == 0])), 4),
            "closed": round(float(np.median(ears[labels == 1])), 4),
        },
        "roc_auc": round(roc_auc(labels, ears), 4),
        "detected_faces": {
            f"dashboard_default_{DASHBOARD_DEFAULT_EAR}": rounded(binary_metrics(labels, classify_closed(ears, DASHBOARD_DEFAULT_EAR))),
            f"tuned_{folds}fold_cv": rounded({k: v for k, v in cv.items() if k != "fold_thresholds"}),
        },
        "fixed_threshold_sweep": {
            str(t): rounded(binary_metrics(labels, classify_closed(ears, t))) for t in SWEEP
        },
        "tuned_threshold": round(tuned, 4),
        "fold_thresholds": [round(t, 4) for t in cv["fold_thresholds"]],
        "end_to_end_all_images": {
            f"dashboard_default_{DASHBOARD_DEFAULT_EAR}": end_to_end(DASHBOARD_DEFAULT_EAR),
        },
        "median_ms_per_image": round(float(np.median([r["ms"] for r in rows])), 2),
        "settings": {"scale": scale, "pad": pad, "folds": folds},
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot(labels, ears, output_dir, tuned)

    click.echo(json.dumps(summary, indent=2))
    click.echo(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
