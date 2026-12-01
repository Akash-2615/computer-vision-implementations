"""
EX7 – Custom Object Detection for Industrial Defect Detection
=============================================================
Dataset  : NEU Surface Defect Detection (NEU-DET)
Model    : YOLOv8n fine-tuned from pre-trained weights
Classes  : crazing, inclusion, patches, pitted_surface,
           rolled-in_scale, scratches
Workflow :
  1. Convert Pascal-VOC XML annotations → YOLO TXT format
  2. Write dataset.yaml
  3. Train YOLOv8 (default 30 epochs, configurable)
  4. Evaluate on validation set (mAP, precision, recall)
  5. Run inference on sample images & display results
"""

import os
import glob
import xml.etree.ElementTree as ET
import shutil
import random
import yaml
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from ultralytics import YOLO

# ─────────────────────────────────────────────
# 0.  GLOBAL CONFIGURATION
# ─────────────────────────────────────────────

BASE_DIR    = Path(__file__).resolve().parent
INPUT_DIR   = BASE_DIR / "industrial_defect_detection_yolov8_input"
NEU_DIR     = BASE_DIR.parent / "shared_neu_det_surface_defect_dataset"
RESULTS_DIR = BASE_DIR / "industrial_defect_detection_yolov8_output"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR     = RESULTS_DIR / "industrial_defect_detection_yolov8_output_yolo_dataset"
YAML_PATH   = OUT_DIR / "dataset.yaml"
RUN_NAME    = "industrial_defect_detection_yolov8_output_run"

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}

# Training hyper-parameters
EPOCHS      = 30
IMG_SIZE    = 200
BATCH_SIZE  = 16
PRETRAINED  = str(INPUT_DIR / "industrial_defect_detection_yolov8_input_yolov8n.pt")   # use local copy if present

# ─────────────────────────────────────────────
# 1.  PASCAL VOC  →  YOLO-TXT CONVERSION
# ─────────────────────────────────────────────

def voc_to_yolo(xml_path: Path, img_w: int = 200, img_h: int = 200) -> list[str]:
    """
    Parse a Pascal-VOC XML file and return a list of YOLO annotation lines.
    Each line: <class_idx> <cx> <cy> <w> <h>  (all values normalised 0-1)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_el = root.find("size")
    if size_el is not None:
        w = int(size_el.findtext("width",  default=str(img_w)))
        h = int(size_el.findtext("height", default=str(img_h)))
    else:
        w, h = img_w, img_h

    lines = []
    for obj in root.findall("object"):
        cls_name = obj.findtext("name", default="").strip()
        if cls_name not in CLASS2IDX:
            continue
        cls_idx = CLASS2IDX[cls_name]

        bb    = obj.find("bndbox")
        xmin  = float(bb.findtext("xmin"))
        ymin  = float(bb.findtext("ymin"))
        xmax  = float(bb.findtext("xmax"))
        ymax  = float(bb.findtext("ymax"))

        cx = ((xmin + xmax) / 2.0) / w
        cy = ((ymin + ymax) / 2.0) / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h

        lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def convert_split(split: str):
    """
    Convert one dataset split (train / validation) from VOC format to YOLO.
    Copies images and writes YOLO .txt label files.
    """
    src_img_root  = NEU_DIR / split / "images"
    src_ann_root  = NEU_DIR / split / "annotations"
    dst_img_dir   = OUT_DIR / split / "images"
    dst_lbl_dir   = OUT_DIR / split / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped   = 0

    for xml_file in src_ann_root.glob("*.xml"):
        stem     = xml_file.stem                         # e.g. "crazing_1"
        cls_name = stem.rsplit("_", 1)[0]               # e.g. "crazing"

        # locate the source image (try jpg / png / bmp)
        img_src = None
        for cls_dir in src_img_root.iterdir():
            for ext in ("jpg", "jpeg", "png", "bmp"):
                candidate = cls_dir / f"{stem}.{ext}"
                if candidate.exists():
                    img_src = candidate
                    break
            if img_src:
                break

        if img_src is None:
            skipped += 1
            continue

        # copy image
        dst_img = dst_img_dir / img_src.name
        shutil.copy2(img_src, dst_img)

        # write YOLO label
        yolo_lines = voc_to_yolo(xml_file)
        if yolo_lines:
            (dst_lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines))
            converted += 1
        else:
            skipped += 1

    print(f"  [{split}] converted={converted}  skipped/no-annotation={skipped}")


def prepare_dataset():
    """Convert NEU-DET from VOC format to YOLO format (both splits)."""
    print("\n" + "="*60)
    print("STEP 1 – Preparing YOLO-format dataset from NEU-DET")
    print("="*60)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        print(f"  YOLO dataset already exists at {OUT_DIR}  → skipping conversion.")
        return

    for split in ("train", "validation"):
        print(f"  Converting '{split}' split …")
        convert_split(split)

    # Print per-class statistics
    print("\n  Per-class annotation counts (train):")
    label_dir = OUT_DIR / "train" / "labels"
    counts = {c: 0 for c in CLASSES}
    for txt in label_dir.glob("*.txt"):
        for line in txt.read_text().splitlines():
            idx = int(line.split()[0])
            counts[CLASSES[idx]] += 1
    for cls, n in counts.items():
        print(f"    {cls:20s}: {n:4d}")


def write_yaml():
    """Write the dataset.yaml required by Ultralytics YOLO."""
    cfg = {
        "path" : str(OUT_DIR),
        "train": "train/images",
        "val"  : "validation/images",
        "nc"   : len(CLASSES),
        "names": CLASSES,
    }
    YAML_PATH.write_text(yaml.dump(cfg, default_flow_style=False))
    print(f"\n  dataset.yaml written → {YAML_PATH}")


# ─────────────────────────────────────────────
# 2.  TRAINING
# ─────────────────────────────────────────────

def train_model() -> YOLO:
    """Fine-tune YOLOv8n on the NEU-DET defect dataset."""
    print("\n" + "="*60)
    print("STEP 2 – Training YOLOv8n on NEU-DET defect dataset")
    print("="*60)

    best_weights = RESULTS_DIR / RUN_NAME / "weights" / "best.pt"
    if best_weights.exists():
        print(f"  Trained weights already found at: {best_weights}")
        print("  Skipping training – loading existing best.pt …")
        return YOLO(str(best_weights))

    weights = PRETRAINED if Path(PRETRAINED).exists() else "yolov8n.pt"
    print(f"  Starting weights : {weights}")
    print(f"  Epochs={EPOCHS}  ImgSize={IMG_SIZE}  Batch={BATCH_SIZE}")

    model = YOLO(weights)
    model.train(
        data      = str(YAML_PATH),
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        name      = RUN_NAME,
        project   = str(RESULTS_DIR),
        exist_ok  = True,
        patience  = 10,          # early stopping
        optimizer = "AdamW",
        lr0       = 1e-3,
        lrf       = 0.01,
        mosaic    = 0.5,
        verbose   = True,
    )
    return model


# ─────────────────────────────────────────────
# 3.  EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model: YOLO):
    """Run validation and print metrics."""
    print("\n" + "="*60)
    print("STEP 3 – Evaluating model on validation set")
    print("="*60)

    metrics = model.val(
        data    = str(YAML_PATH),
        imgsz   = IMG_SIZE,
        project = str(RESULTS_DIR / "industrial_defect_detection_yolov8_output_ultralytics_runs" / "detect"),
        name    = "val",
        exist_ok = True,
        verbose = True,
    )

    print("\n  ─── Key Metrics ───")
    print(f"  mAP@0.50      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.50:0.95 : {metrics.box.map:.4f}")
    print(f"  Precision     : {metrics.box.mp:.4f}")
    print(f"  Recall        : {metrics.box.mr:.4f}")

    # Per-class breakdown
    if hasattr(metrics.box, "ap_class_index"):
        print("\n  Per-class AP@0.50:")
        for idx, ap in zip(metrics.box.ap_class_index, metrics.box.ap50):
            print(f"    {CLASSES[idx]:20s}: {ap:.4f}")

    # ── Plot mAP bar chart ──────────────────────────────────
    try:
        ap50_vals  = metrics.box.ap50
        ap_classes = [CLASSES[i] for i in metrics.box.ap_class_index]
        colors     = plt.cm.Set2(np.linspace(0, 1, len(ap_classes)))

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(ap_classes, ap50_vals, color=colors, edgecolor="black", linewidth=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_title("Per-class AP@0.50 – NEU-DET Defect Detection", fontsize=14, fontweight="bold")
        ax.set_xlabel("Defect Class")
        ax.set_ylabel("AP@0.50")
        ax.set_xticklabels(ap_classes, rotation=20, ha="right")
        for bar, val in zip(bars, ap50_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        chart_path = RESULTS_DIR / "industrial_defect_detection_yolov8_output_per_class_ap50.png"
        plt.savefig(chart_path, dpi=150)
        plt.show(block=False); plt.pause(2); plt.close("all")
        print(f"\n  Saved AP chart → {chart_path}")
    except Exception as e:
        print(f"  (Could not plot AP chart: {e})")

    return metrics


# ─────────────────────────────────────────────
# 4.  INFERENCE & VISUALISATION
# ─────────────────────────────────────────────

# Vivid colour palette for 6 classes
PALETTE = [
    (255,  80,  80),   # crazing       – red
    ( 80, 200, 120),   # inclusion     – green
    ( 80, 160, 255),   # patches       – blue
    (255, 200,  60),   # pitted_surface– yellow
    (180,  80, 255),   # rolled-in_scale– purple
    ( 60, 220, 220),   # scratches     – cyan
]


def draw_detections(img_bgr: np.ndarray, result, conf_thresh: float = 0.25) -> np.ndarray:
    """Overlay bounding boxes + labels on a BGR image."""
    canvas = img_bgr.copy()
    # Convert grayscale to BGR if needed
    if len(canvas.shape) == 2 or canvas.shape[2] == 1:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    boxes = result.boxes
    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue
        cls_idx = int(box.cls[0])
        label   = CLASSES[cls_idx]
        color   = PALETTE[cls_idx % len(PALETTE)]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Bounding box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # Label background
        text  = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(canvas, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(canvas, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run_inference(model: YOLO, n_samples: int = 12):
    """
    Pick random validation images, run inference, and display a grid.
    Also saves the annotated grid as a PNG.
    """
    print("\n" + "="*60)
    print("STEP 4 – Inference on sample validation images")
    print("="*60)

    val_img_dir = OUT_DIR / "validation" / "images"
    all_imgs    = list(val_img_dir.glob("*.jpg")) + list(val_img_dir.glob("*.png"))

    if not all_imgs:
        print("  No validation images found – skipping inference demo.")
        return

    # Stratified sampling – pick 2 images per class where possible
    class_buckets = {c: [] for c in CLASSES}
    for p in all_imgs:
        for cls in CLASSES:
            if p.stem.startswith(cls):
                class_buckets[cls].append(p)
                break

    sampled = []
    per_cls = max(1, n_samples // len(CLASSES))
    for cls, imgs in class_buckets.items():
        sampled.extend(random.sample(imgs, min(per_cls, len(imgs))))
    random.shuffle(sampled)
    sampled = sampled[:n_samples]

    print(f"  Running inference on {len(sampled)} images …")
    results = model.predict(
        source    = [str(p) for p in sampled],
        imgsz     = IMG_SIZE,
        conf      = 0.25,
        verbose   = False,
    )

    # ── Compose a grid ─────────────────────────────────────
    cols     = 4
    rows     = (len(sampled) + cols - 1) // cols
    cell_h   = 220
    cell_w   = 220
    gap      = 6
    grid_h   = rows * (cell_h + gap) + gap
    grid_w   = cols * (cell_w + gap) + gap
    grid     = np.full((grid_h, grid_w, 3), 40, dtype=np.uint8)   # dark bg

    for idx, (img_path, result) in enumerate(zip(sampled, results)):
        raw = cv2.imread(str(img_path))
        if raw is None:
            raw = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        annotated = draw_detections(raw, result)
        annotated = cv2.resize(annotated, (cell_w, cell_h))

        r = idx // cols
        c = idx  % cols
        y0 = gap + r * (cell_h + gap)
        x0 = gap + c * (cell_w + gap)
        grid[y0:y0+cell_h, x0:x0+cell_w] = annotated

    # Legend strip at top
    legend_h = 32
    legend   = np.full((legend_h, grid_w, 3), 25, dtype=np.uint8)
    lx = 10
    for i, (cls, col) in enumerate(zip(CLASSES, PALETTE)):
        cv2.rectangle(legend, (lx, 8), (lx + 16, 24), col, -1)
        cv2.putText(legend, cls, (lx + 20, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
        lx += 160

    final = np.vstack([legend, grid])

    out_path = RESULTS_DIR / "industrial_defect_detection_yolov8_output_inference_grid.png"
    cv2.imwrite(str(out_path), final)
    print(f"  Saved inference grid → {out_path}")

    # Show with matplotlib (handles colour conversion for display)
    plt.figure(figsize=(14, 8))
    plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("YOLOv8 – NEU-DET Industrial Defect Detection (Inference)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "industrial_defect_detection_yolov8_output_inference_display.png"), dpi=150)
    plt.show(block=False); plt.pause(2); plt.close("all")


# ─────────────────────────────────────────────
# 5.  TRAINING-CURVE PLOT (from results.csv)
# ─────────────────────────────────────────────

def plot_training_curves():
    """Read Ultralytics results.csv and plot loss / mAP curves."""
    import pandas as pd

    csv_path = RESULTS_DIR / RUN_NAME / "results.csv"
    if not csv_path.exists():
        print(f"\n  results.csv not found at {csv_path} – skipping curve plot.")
        return

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Training Metrics – NEU-DET YOLOv8", fontsize=14, fontweight="bold")

    # Loss curves
    ax = axes[0]
    for col in ["train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss"]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=col)
    ax.set_title("Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.5)

    # mAP curves
    ax = axes[1]
    for col in ["metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=col)
    ax.set_title("mAP Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    curve_path = RESULTS_DIR / "industrial_defect_detection_yolov8_output_training_curves.png"
    plt.savefig(curve_path, dpi=150)
    plt.show(block=False); plt.pause(2); plt.close("all")
    print(f"\n  Saved training curves → {curve_path}")


# ─────────────────────────────────────────────
# 6.  MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "★"*60)
    print("  EX7 – Industrial Defect Detection with YOLOv8 (NEU-DET)")
    print("★"*60)
    print(f"  Dataset  : {NEU_DIR}")
    print(f"  Output   : {RESULTS_DIR}")
    print(f"  Classes  : {CLASSES}")

    # ── Step 1: Prepare dataset ──────────────────────────────
    prepare_dataset()
    write_yaml()

    # ── Step 2: Train ────────────────────────────────────────
    model = train_model()

    # Reload best weights after training
    best_weights = RESULTS_DIR / RUN_NAME / "weights" / "best.pt"
    if best_weights.exists():
        print(f"\n  Loading best weights: {best_weights}")
        model = YOLO(str(best_weights))
    else:
        print("\n  Warning: best.pt not found, using last trained weights.")

    # ── Step 3: Evaluate ─────────────────────────────────────
    evaluate_model(model)

    # ── Step 4: Inference demo ───────────────────────────────
    run_inference(model, n_samples=12)

    # ── Step 5: Training curves ──────────────────────────────
    plot_training_curves()

    print("\n" + "★"*60)
    print("  EX7 Complete!  All results saved to:", RESULTS_DIR)
    print("★"*60)


if __name__ == "__main__":
    main()
