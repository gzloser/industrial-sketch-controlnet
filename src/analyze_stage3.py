"""Stage 3 analysis: edge agreement of Model A and Model B against Canny conditions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent

def display_path(path):
    """Keep local directories out of shared metrics and status files."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT.parent).as_posix()
    except ValueError:
        return "external/" + path.name

DATASET = ROOT.parent / "data" / "Industrial_Sketch_Dataset"
TOLERANCES = (0, 2, 4, 6)
CAT_EN = {"简单结构": "Simple", "中等结构": "Medium", "复杂结构": "Complex"}


def read_metadata():
    with open(DATASET / "Metadata.csv", "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def edge_scores(gen_rgb: np.ndarray, control_u8: np.ndarray):
    gray = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2GRAY)
    ge = cv2.Canny(gray, 50, 150)
    gb = ge > 0
    cb = control_u8 > 0
    out = {}
    for tol in TOLERANCES:
        if tol == 0:
            gd, cd = gb, cb
        else:
            kernel = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
            gd = cv2.dilate(ge, kernel) > 0
            cd = cv2.dilate(control_u8, kernel) > 0
        precision = float(cd[gb].mean()) if gb.any() else 0.0
        recall = float(gd[cb].mean()) if cb.any() else 0.0
        f1 = 2.0 * precision * recall / (precision + recall + 1e-9)
        iou = float((gd & cd).sum()) / float((gd | cd).sum()) if (gd | cd).any() else 0.0
        out[str(tol)] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "iou": round(iou, 4),
        }
    return out, round(float(gb.mean()), 6)


def load_status(path: Path):
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {item["id"]: item for item in data.get("items", [])}


def aggregate(items):
    agg = {}
    for tol in map(str, TOLERANCES):
        vals = [item["edge_scores"][tol] for item in items]
        agg[tol] = {
            k: round(float(np.mean([v[k] for v in vals])), 4)
            for k in ("precision", "recall", "f1", "iou")
        }
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated-dir", default="Generated/512_s12")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--comparison-dir", default="")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    gen_root = Path(args.generated_dir)
    if not gen_root.is_absolute():
        gen_root = ROOT / gen_root
    cmp_root = Path(args.comparison_dir) if args.comparison_dir else ROOT / "Comparison" / gen_root.name
    if not cmp_root.is_absolute():
        cmp_root = ROOT / cmp_root
    cmp_root.mkdir(parents=True, exist_ok=True)

    rows = read_metadata()
    status = {
        "A": load_status(gen_root / "status_ModelA.json"),
        "B": load_status(gen_root / "status_ModelB.json"),
    }
    size = args.size
    records = []
    samples = []
    for row in rows:
        sid = row["编号"]
        stem = Path(row["Original路径"]).stem
        original = Image.open(DATASET / row["Original路径"]).convert("RGB")
        canny_gray = Image.open(DATASET / row["Canny路径"]).convert("L")
        if canny_gray.size != (size, size):
            canny_gray = canny_gray.resize((size, size), Image.LANCZOS)
        control_u8 = np.array(canny_gray)
        sample = {
            "id": sid, "stem": stem, "category": row["零件类别"],
            "name_cn": row["零件名称"], "original": original,
            "canny": control_u8, "images": {}, "metrics": {},
        }
        for model in ("A", "B"):
            path = gen_root / f"Model{model}" / f"{stem}_Model{model}.png"
            item = {}
            if path.exists():
                img = Image.open(path).convert("RGB")
                if img.size != (size, size):
                    img = img.resize((size, size), Image.LANCZOS)
                scores, generated_edge_ratio = edge_scores(np.array(img), control_u8)
                item = {
                    "id": sid, "category": row["零件类别"], "name_cn": row["零件名称"],
                    "model": model, "output": display_path(path),
                    "gen_sec": status[model].get(sid, {}).get("gen_sec"),
                    "generated_edge_ratio": generated_edge_ratio,
                    "control_edge_ratio": round(float((control_u8 > 0).mean()), 6),
                    "edge_scores": scores,
                }
                sample["images"][model] = img
                sample["metrics"][model] = item
                records.append(item)
            else:
                print(f"[missing] {display_path(path)}")
        samples.append(sample)

    # metrics csv (utf-8-sig for Excel)
    csv_path = cmp_root / "metrics.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "编号", "零件类别", "零件名称", "模型", "生成耗时秒",
            "生成图边缘占比", "控制图边缘占比",
        ]
        for tol in TOLERANCES:
            fieldnames += [f"P@{tol}", f"R@{tol}", f"F1@{tol}", f"IoU@{tol}"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in records:
            rowd = {
                "编号": item["id"], "零件类别": item["category"], "零件名称": item["name_cn"],
                "模型": "A(SD1.5)" if item["model"] == "A" else "B(SD1.5+ControlNet)",
                "生成耗时秒": item["gen_sec"],
                "生成图边缘占比": item["generated_edge_ratio"],
                "控制图边缘占比": item["control_edge_ratio"],
            }
            for tol in map(str, TOLERANCES):
                s = item["edge_scores"][tol]
                rowd[f"P@{tol}"] = s["precision"]
                rowd[f"R@{tol}"] = s["recall"]
                rowd[f"F1@{tol}"] = s["f1"]
                rowd[f"IoU@{tol}"] = s["iou"]
            writer.writerow(rowd)

    summary = {
        "generated_dir": display_path(gen_root),
        "size": size,
        "tolerances_px": list(TOLERANCES),
        "n_samples": len(samples),
        "metric_definitions": {
            "precision": "fraction of generated-image Canny edges within tolerance of the control Canny edges",
            "recall": "fraction of control Canny edges within tolerance of the generated-image Canny edges",
            "f1": "harmonic mean of precision and recall",
            "iou": "IoU of the two tolerance-dilated edge masks",
            "generated_edge_ratio": "fraction of generated-image pixels that are Canny edges",
        },
        "overall": {},
        "by_category": {},
        "delta_B_minus_A": {},
    }
    for model in ("A", "B"):
        items = [r for r in records if r["model"] == model]
        summary["overall"][model] = aggregate(items)
    categories = ["简单结构", "中等结构", "复杂结构"]
    for cat in categories:
        summary["by_category"][cat] = {}
        for model in ("A", "B"):
            items = [r for r in records if r["model"] == model and r["category"] == cat]
            summary["by_category"][cat][model] = aggregate(items) if items else {}
    for tol in map(str, TOLERANCES):
        summary["delta_B_minus_A"][tol] = {}
        for k in ("precision", "recall", "f1", "iou"):
            a = summary["overall"].get("A", {}).get(tol, {}).get(k)
            b = summary["overall"].get("B", {}).get(tol, {}).get(k)
            summary["delta_B_minus_A"][tol][k] = round(b - a, 4) if (a is not None and b is not None) else None

    by_cat_csv = cmp_root / "metrics_by_category.csv"
    with open(by_cat_csv, "w", encoding="utf-8-sig", newline="") as f:
        fields = ["零件类别", "模型"] + [f"{prefix}@{tol}" for tol in TOLERANCES for prefix in ("P", "R", "F1", "IoU")]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for cat in categories:
            for model in ("A", "B"):
                rowd = {"零件类别": cat, "模型": "A(SD1.5)" if model == "A" else "B(SD1.5+ControlNet)"}
                for tol in map(str, TOLERANCES):
                    s = summary["by_category"][cat][model].get(tol, {})
                    rowd[f"P@{tol}"] = s.get("precision")
                    rowd[f"R@{tol}"] = s.get("recall")
                    rowd[f"F1@{tol}"] = s.get("f1")
                    rowd[f"IoU@{tol}"] = s.get("iou")
                writer.writerow(rowd)

    with open(cmp_root / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    print("delta_B_minus_A:", json.dumps(summary["delta_B_minus_A"], ensure_ascii=False))
    print("csv:", display_path(csv_path))
    print("summary:", display_path(cmp_root / "metrics_summary.json"))

    if args.skip_figures:
        return

    # per-sample 4-panel comparisons and overview sheets
    for s in samples:
        if not all(m in s["images"] for m in ("A", "B")):
            continue
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
        panels = [
            ("Original lineart", s["original"], None),
            ("Canny condition", s["canny"], "gray"),
            ("Model A: SD1.5", s["images"]["A"], None),
            ("Model B: SD1.5 + ControlNet-Canny", s["images"]["B"], None),
        ]
        for ax, (title, img, cmap) in zip(axes, panels):
            ax.imshow(img, cmap=cmap)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        fig.suptitle(f"{s['id']}  {s['stem']}  ({CAT_EN[s['category']]})", fontsize=11)
        fig.tight_layout()
        fig.savefig(cmp_root / f"{s['id']}_{s['stem']}_compare.png", dpi=110)
        plt.close(fig)

    for model, title in (("A", "Model A: Stable Diffusion 1.5 (text only)"),
                         ("B", "Model B: Stable Diffusion 1.5 + ControlNet-Canny")):
        present = [s for s in samples if model in s["images"]]
        if not present:
            continue
        fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
        for ax in axes.flat:
            ax.axis("off")
        for ax, s in zip(axes.flat, present):
            ax.imshow(s["images"][model])
            ax.set_title(f"{s['id']} {CAT_EN[s['category']]}", fontsize=9)
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(cmp_root / f"overview_Model{model}.png", dpi=100)
        plt.close(fig)

    # mean F1 curve + per-category bar at 4 px
    cats = ["简单结构", "中等结构", "复杂结构"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    for model, label in (("A", "A: SD1.5"), ("B", "B: SD1.5+ControlNet-Canny")):
        if summary["overall"].get(model):
            ys = [summary["overall"][model][str(t)]["f1"] for t in TOLERANCES]
            ax.plot(TOLERANCES, ys, marker="o", label=label)
            for x, y in zip(TOLERANCES, ys):
                ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("tolerance (px)")
    ax.set_ylabel("mean edge F1")
    ax.set_xticks(TOLERANCES)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Edge F1 vs tolerance (all 12 samples)")

    ax = axes[1]
    x = np.arange(len(cats))
    width = 0.36
    for i, (model, label) in enumerate((("A", "A"), ("B", "B"))):
        vals = [summary["by_category"][cat].get(model, {}).get("4", {}).get("f1", 0.0) for cat in cats]
        ax.bar(x + (i - 0.5) * width, vals, width=width, label=label)
        for xi, v in zip(x + (i - 0.5) * width, vals):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([CAT_EN[c] for c in cats])
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean edge F1 @ 4 px")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Structure agreement by complexity")
    fig.tight_layout()
    fig.savefig(cmp_root / "metrics_f1_curve.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
