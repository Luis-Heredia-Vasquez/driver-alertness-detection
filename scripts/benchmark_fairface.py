#!/usr/bin/env python
"""
Check the eye-closed rule for differences across race, gender and age groups.

Uses the FairFace validation set (10,954 face photos, CC BY 4.0) whose race,
gender and age labels were made by human annotators. FairFace does not say
whether the eyes are open, but almost all of its photos are posed portraits
with open eyes, so the share of faces the rule calls "closed" is an upper
bound on the false-alarm rate (a real blink in the photo also counts).

Each photo goes through the same steps as a dashboard frame: MediaPipe
FaceMesh, EAR, head pose and the tracking-confidence score. Frames the
dashboard would not trust (confidence below 0.3) are counted separately,
because the dashboard ignores them instead of raising an alarm.

Download from https://github.com/joojs/fairface: the "Padding=0.25" image zip
(only the val/ folder is needed) and the validation label CSV, and place them
so that data/FairFace/val/ and data/FairFace/fairface_label_val.csv exist.

Usage:
    python scripts/benchmark_fairface.py --data-dir data/FairFace
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import click
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.landmark_extractor import (  # noqa: E402
    FrameProcessor, frame_brightness, tracking_confidence,
)

FIXED_THRESHOLD = 0.18     # dashboard default before calibration
CLOSED_RATIO = 0.7         # calibration: threshold = 70% of the user's open-eye EAR
MIN_THRESHOLD = 0.12       # calibration clamps (static/js/alert_logic.js)
MIN_CONFIDENCE = 0.3       # dashboard ignores frames below this
TYPICAL_CLOSED_EAR = 0.076  # median closed-eye EAR measured on CEW
ADULT_AGES = {"20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"}
AGE_ORDER = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"]


def measure(data_dir: Path, labels_csv: Path):
    processor = FrameProcessor(static_image_mode=True, max_num_faces=1)
    rows = []
    with open(labels_csv, newline="") as f:
        for item in csv.DictReader(f):
            image = cv2.imread(str(data_dir / item["file"]))
            if image is None:
                continue
            h, w = image.shape[:2]
            feat = processor.process(image)
            conf = tracking_confidence(feat.face_detected, feat.face_width, feat.yaw,
                                       feat.pitch, frame_brightness(image))
            rows.append({
                "file": item["file"],
                "race": item["race"],
                "gender": item["gender"],
                "age": item["age"],
                "face_detected": int(feat.face_detected),
                "confidence": conf,
                "ear": round((feat.ear_left + feat.ear_right) / 2, 5),
                "yaw": round(feat.yaw, 2),
                "pitch": round(feat.pitch, 2),
            })
    return rows


def group_stats(rows):
    detected = [r for r in rows if r["face_detected"]]
    trusted = [r for r in detected if r["confidence"] >= MIN_CONFIDENCE]
    ears = np.array([r["ear"] for r in trusted])
    out = {
        "photos": len(rows),
        "face_found": round(len(detected) / len(rows), 4) if rows else 0.0,
        "trusted": round(len(trusted) / len(rows), 4) if rows else 0.0,
        "n_trusted": len(trusted),
    }
    if len(ears):
        p10 = float(np.percentile(ears, 10))
        out.update({
            "median_ear": round(float(np.median(ears)), 4),
            "p10_ear": round(p10, 4),
            "called_closed_fixed": round(float(np.mean(ears < FIXED_THRESHOLD)), 4),
            # Threshold calibration would give a person at the 10th percentile
            # of open-eye EAR; it should stay above a typical closed eye
            "calibrated_threshold_p10": round(max(MIN_THRESHOLD, p10 * CLOSED_RATIO), 4),
        })
    return out


def by(rows, key, order=None, keep=None):
    groups = defaultdict(list)
    for r in rows:
        if keep is None or keep(r):
            groups[r[key]].append(r)
    names = order if order else sorted(groups)
    return {name: group_stats(groups[name]) for name in names if name in groups}


def plot(rows, output_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        click.echo("matplotlib not installed, skipping plot")
        return
    adults = [r for r in rows if r["age"] in ADULT_AGES and r["face_detected"]
              and r["confidence"] >= MIN_CONFIDENCE]
    races = sorted({r["race"] for r in adults})
    data = [[r["ear"] for r in adults if r["race"] == race] for race in races]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, showfliers=False, whis=(5, 95))
    ax.set_xticks(range(1, len(races) + 1))
    ax.set_xticklabels([r.replace("_", " ") for r in races], rotation=20)
    ax.axhline(FIXED_THRESHOLD, color="black", linestyle="--", linewidth=1,
               label=f"Fixed threshold ({FIXED_THRESHOLD})")
    ax.axhline(TYPICAL_CLOSED_EAR, color="#d95f02", linestyle=":", linewidth=1.5,
               label=f"Typical closed eye ({TYPICAL_CLOSED_EAR})")
    ax.set_ylabel("Average EAR")
    ax.set_title("EAR by FairFace race group, adults (whiskers: 5th to 95th percentile)")
    ax.set_ylim(0, 0.5)
    ax.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "ear_by_group.png", dpi=120)
    plt.close(fig)


@click.command()
@click.option("--data-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=Path("data/FairFace"), show_default=True)
@click.option("--labels", "labels_name", default="fairface_label_val.csv", show_default=True)
@click.option("--output-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("results/fairface"), show_default=True)
@click.option("--save-csv/--no-save-csv", default=False, help="Also write per-image values")
def main(data_dir, labels_name, output_dir, save_csv):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = measure(data_dir, data_dir / labels_name)
    if save_csv:
        with open(output_dir / "per_image.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def adult(r):
        return r["age"] in ADULT_AGES

    summary = {
        "dataset": "FairFace validation set, padding 0.25 (Karkkainen and Joo, WACV 2021)",
        "settings": {
            "fixed_threshold": FIXED_THRESHOLD, "closed_ratio": CLOSED_RATIO,
            "min_threshold": MIN_THRESHOLD, "min_confidence": MIN_CONFIDENCE,
            "typical_closed_ear": TYPICAL_CLOSED_EAR,
        },
        "all_adults": group_stats([r for r in rows if adult(r)]),
        "race_adults": by(rows, "race", keep=adult),
        "gender_adults": by(rows, "gender", keep=adult),
        "age_all": by(rows, "age", order=AGE_ORDER),
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot(rows, output_dir)
    click.echo(json.dumps(summary, indent=2))
    click.echo(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
