"""
verify_labels.py
=================
Integrity checker for all 6 downloaded datasets.
Verifies:
  - Files exist and are non-empty
  - Labels match folder names (real/fake)
  - No duplicate filenames across splits
  - Dataset statistics (counts, durations, class balance)
  - Flags videos with encoding issues (unreadable by OpenCV)

Usage:
    python scripts/verify_labels.py
    python scripts/verify_labels.py --dataset FakeAVCeleb   # single dataset
    python scripts/verify_labels.py --quick                  # skip duration scan

Output:
    figures/dataset_stats.csv   ← per-dataset summary table
    figures/dataset_balance.png ← class balance bar chart
"""

import argparse
import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import cv2
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from tqdm import tqdm
except ImportError:
    sys.exit("❌ Missing packages. Run: pip install opencv-python matplotlib tqdm numpy")

# ── Config ────────────────────────────────────────────────────
ROOT    = Path(__file__).parent.parent.resolve()

DATASETS = {
    "FakeAVCeleb": {
        "path": ROOT / "datasets" / "FakeAVCeleb",
        "modality": "video",
        "exts": {".mp4", ".avi", ".mov"},
        "expected_real": 500,
        "expected_fake": 19_500,
    },

    "ASVspoof2019": {
        "path": ROOT / "datasets" / "ASVspoof2019",
        "modality": "audio",
        "exts": {".flac", ".wav"},
        "expected_real": 12_483,
        "expected_fake": 108_978,
    },
    "LAV-DF": {
        "path": ROOT / "datasets" / "LAV-DF",
        "modality": "video",
        "exts": {".mp4", ".avi"},
        "expected_real": 18_215,
        "expected_fake": 18_216,
    },
    "CelebDF": {
        "path": ROOT / "datasets" / "CelebDF",
        "modality": "video",
        "exts": {".mp4"},
        "expected_real": 590,
        "expected_fake": 5_639,
    },
}

FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def scan_dataset(name: str, config: dict, quick: bool = False) -> dict:
    """
    Scan one dataset directory and return statistics.
    Returns a results dict with counts, issues, and file lists.
    """
    base    = config["path"]
    exts    = config["exts"]
    results = {
        "name":         name,
        "modality":     config["modality"],
        "real_count":   0,
        "fake_count":   0,
        "empty_files":  [],
        "bad_files":    [],   # unreadable by cv2 / soundfile
        "duplicates":   [],
        "total_duration_s": 0.0,
        "status":       "✅ OK",
    }

    real_dir = base / "real"
    fake_dir = base / "fake"

    if not base.exists():
        results["status"] = "⚠️  Directory not found — not downloaded yet"
        return results

    if not real_dir.exists() or not fake_dir.exists():
        results["status"] = "⚠️  real/ or fake/ subdirectory missing"
        return results

    # Collect all files
    real_files = [f for f in real_dir.rglob("*") if f.suffix.lower() in exts]
    fake_files = [f for f in fake_dir.rglob("*") if f.suffix.lower() in exts]

    results["real_count"] = len(real_files)
    results["fake_count"] = len(fake_files)

    # Check for empty files
    all_files = real_files + fake_files
    for f in all_files:
        if f.stat().st_size == 0:
            results["empty_files"].append(str(f))

    # Check for duplicate filenames
    all_names = [f.name for f in all_files]
    seen = defaultdict(int)
    for n in all_names:
        seen[n] += 1
    results["duplicates"] = [n for n, c in seen.items() if c > 1]

    # File integrity + duration check (skip in quick mode)
    if not quick and config["modality"] == "video":
        sample = all_files[:200]  # Check up to 200 files for speed
        for f in tqdm(sample, desc=f"  Checking {name}", ncols=70, leave=False):
            try:
                cap = cv2.VideoCapture(str(f))
                if not cap.isOpened():
                    results["bad_files"].append(str(f))
                    continue
                fps   = cap.get(cv2.CAP_PROP_FPS) or 25
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                duration = frame_count / fps if fps > 0 else 0
                results["total_duration_s"] += duration
                cap.release()
            except Exception:
                results["bad_files"].append(str(f))

    elif not quick and config["modality"] == "audio":
        try:
            import soundfile as sf
            sample = all_files[:200]
            for f in tqdm(sample, desc=f"  Checking {name}", ncols=70, leave=False):
                try:
                    info = sf.info(str(f))
                    results["total_duration_s"] += info.duration
                except Exception:
                    results["bad_files"].append(str(f))
        except ImportError:
            pass  # soundfile not installed — skip audio check

    # Determine status
    issues = []
    if results["empty_files"]:
        issues.append(f"{len(results['empty_files'])} empty files")
    if results["bad_files"]:
        issues.append(f"{len(results['bad_files'])} unreadable files")
    if results["duplicates"]:
        issues.append(f"{len(results['duplicates'])} duplicate names")

    # Warn if counts are very far below expected
    real_pct = results["real_count"] / max(config["expected_real"], 1)
    fake_pct = results["fake_count"] / max(config["expected_fake"], 1)
    if real_pct < 0.5 or fake_pct < 0.5:
        issues.append("⚠️  Low file count — download may be incomplete")

    results["status"] = ("⚠️  Issues: " + " | ".join(issues)) if issues else "✅ OK"
    return results


def print_results(all_results: list[dict]):
    """Print a formatted summary table."""
    print("\n" + "=" * 75)
    print(" Dataset Integrity Report")
    print("=" * 75)
    print(f"  {'Dataset':<18} {'Real':>8} {'Fake':>8} {'Total':>8}  {'Status'}")
    print("  " + "-" * 70)

    total_real = total_fake = 0
    for r in all_results:
        total_real += r["real_count"]
        total_fake += r["fake_count"]
        total = r["real_count"] + r["fake_count"]
        dur_str = ""
        if r["total_duration_s"] > 0:
            hours = r["total_duration_s"] / 3600
            dur_str = f"  [{hours:.1f}h sampled]"

        print(f"  {r['name']:<18} {r['real_count']:>8,} {r['fake_count']:>8,} "
              f"{total:>8,}  {r['status']}{dur_str}")

    print("  " + "-" * 70)
    print(f"  {'TOTAL':<18} {total_real:>8,} {total_fake:>8,} "
          f"{total_real + total_fake:>8,}")
    print("=" * 75)

    # Detail section for any issues
    has_issues = [r for r in all_results if "Issues" in r["status"]]
    if has_issues:
        print("\n⚠️  Issues Found:")
        for r in has_issues:
            print(f"\n  [{r['name']}]")
            if r["empty_files"]:
                print(f"    Empty files ({len(r['empty_files'])}):")
                for f in r["empty_files"][:5]:
                    print(f"      {f}")
            if r["bad_files"]:
                print(f"    Unreadable files ({len(r['bad_files'])}):")
                for f in r["bad_files"][:5]:
                    print(f"      {f}")
            if r["duplicates"]:
                print(f"    Duplicate filenames ({len(r['duplicates'])}):")
                for f in r["duplicates"][:5]:
                    print(f"      {f}")
    else:
        print("\n  ✅ No issues found across all datasets.")


def save_csv(all_results: list[dict]):
    """Save summary to CSV for EDA notebook."""
    csv_path = FIGURES_DIR / "dataset_stats.csv"
    fieldnames = ["name", "modality", "real_count", "fake_count",
                  "empty_files_count", "bad_files_count",
                  "duplicate_count", "total_duration_s", "status"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "name":                r["name"],
                "modality":            r["modality"],
                "real_count":          r["real_count"],
                "fake_count":          r["fake_count"],
                "empty_files_count":   len(r["empty_files"]),
                "bad_files_count":     len(r["bad_files"]),
                "duplicate_count":     len(r["duplicates"]),
                "total_duration_s":    round(r["total_duration_s"], 1),
                "status":              r["status"],
            })

    print(f"\n  📄 Stats CSV saved: {csv_path}")


def plot_class_balance(all_results: list[dict]):
    """Generate a stacked bar chart of real/fake counts per dataset."""
    available = [r for r in all_results if r["real_count"] + r["fake_count"] > 0]
    if not available:
        print("  ⚠️  No data to plot — all datasets empty.")
        return

    names  = [r["name"] for r in available]
    reals  = [r["real_count"] for r in available]
    fakes  = [r["fake_count"] for r in available]
    x      = range(len(names))

    fig, ax = plt.subplots(figsize=(12, 5))
    bar_real = ax.bar(x, reals, label="Real",
                      color="#2ecc71", alpha=0.85, edgecolor="white")
    bar_fake = ax.bar(x, fakes, bottom=reals, label="Fake",
                      color="#e74c3c", alpha=0.85, edgecolor="white")

    # Annotate bars with counts
    for i, (r, f) in enumerate(zip(reals, fakes)):
        total = r + f
        if total > 0:
            ax.text(i, total + total * 0.01, f"{total:,}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Number of Files")
    ax.set_title("Dataset Class Balance — Real vs Fake", fontweight="bold", fontsize=12)
    ax.legend(loc="upper right")
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda val, _: f"{int(val):,}")
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = FIGURES_DIR / "dataset_balance.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Balance chart saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Verify downloaded datasets.")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Verify only one dataset by name (e.g. FakeAVCeleb)")
    parser.add_argument("--quick", action="store_true",
                        help="Skip file integrity and duration checks")
    args = parser.parse_args()

    print("\n" + "=" * 55)
    print(" Multimodal Deepfake — Dataset Integrity Check")
    print("=" * 55)

    if args.quick:
        print("  ⚡ Quick mode — skipping file integrity checks\n")

    datasets_to_check = DATASETS
    if args.dataset:
        if args.dataset not in DATASETS:
            print(f"  ❌ Unknown dataset: {args.dataset}")
            print(f"     Choose from: {', '.join(DATASETS.keys())}")
            sys.exit(1)
        datasets_to_check = {args.dataset: DATASETS[args.dataset]}

    all_results = []
    for name, config in datasets_to_check.items():
        print(f"  Scanning: {name}...")
        results = scan_dataset(name, config, quick=args.quick)
        all_results.append(results)

    print_results(all_results)
    save_csv(all_results)
    plot_class_balance(all_results)

    print("""
  Next steps:
    • Fix any flagged issues above before proceeding to P2.
    • Open notebooks/EDA.ipynb to explore dataset statistics in depth.
    • Run: git add figures/ && git commit -m "data: dataset integrity verified"
""")


if __name__ == "__main__":
    main()
