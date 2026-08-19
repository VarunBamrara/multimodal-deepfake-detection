"""
script_02_download_asvspoof.py
===============================
Downloads ASVspoof 2019 (LA partition) from Zenodo — free, no auth.
~5 GB total across 3 parts (train, dev, eval).

Dataset: https://zenodo.org/records/2613739
Paper: "ASVspoof 2019: A large-scale public database of synthetic,
        converted and replayed speech"

Usage:
    python scripts/script_02_download_asvspoof.py

Output:
    datasets/ASVspoof2019/
        real/   ← bonafide utterances (genuine speech)
        fake/   ← spoofed utterances (TTS / voice conversion)
        meta/   ← protocol / label files
"""

import os
import sys
import zipfile
import shutil
import urllib.request
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("❌ tqdm not found. Run: pip install tqdm")

# ── Config ────────────────────────────────────────────────────
ZENODO_FILES = [
    {
        "name": "LA.zip",
        "url": "https://zenodo.org/records/2613739/files/LA.zip",
        "size_gb": 4.84,
    },
]

# Protocol/label files (tiny — download separately)
PROTOCOL_URL = (
    "https://zenodo.org/records/2613739/files/"
    "ASVspoof2019_LA_cm_protocols.zip"
)

ROOT       = Path(__file__).parent.parent.resolve()
OUTPUT_DIR = ROOT / "datasets" / "ASVspoof2019"
TMP_DIR    = ROOT / "datasets" / "_tmp_asvspoof"

# Label used in protocol files to identify bonafide vs spoof
BONAFIDE_LABEL = "bonafide"
SPOOF_LABEL    = "spoof"


class ProgressBar:
    """tqdm-based download progress bar for urllib."""
    def __init__(self, desc="Downloading"):
        self.pbar = None
        self.desc = desc

    def __call__(self, block_num, block_size, total_size):
        if self.pbar is None:
            self.pbar = tqdm(
                total=total_size, unit="B", unit_scale=True,
                desc=f"  {self.desc}", ncols=70
            )
        downloaded = block_num * block_size
        self.pbar.update(min(block_size, total_size - downloaded + block_size))

    def close(self):
        if self.pbar:
            self.pbar.close()


def download_file(url: str, dest: Path, desc: str = "Downloading"):
    """Download a single file with progress bar and resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: check partial download
    headers = {}
    start_byte = 0
    if dest.exists():
        start_byte = dest.stat().st_size
        headers["Range"] = f"bytes={start_byte}-"
        print(f"  ↩️  Resuming from byte {start_byte:,}...")

    try:
        req = urllib.request.Request(url, headers=headers)
        pb = ProgressBar(desc=desc)

        with urllib.request.urlopen(req) as response, \
             open(dest, "ab" if start_byte else "wb") as f:
            total = int(response.headers.get("Content-Length", 0)) + start_byte
            pb.pbar = tqdm(
                total=total, initial=start_byte,
                unit="B", unit_scale=True,
                desc=f"  {desc}", ncols=70
            )
            chunk = 8192
            while True:
                data = response.read(chunk)
                if not data:
                    break
                f.write(data)
                pb.pbar.update(len(data))
        pb.close()
        print(f"  ✅ Downloaded: {dest.name}")

    except Exception as e:
        print(f"  ❌ Failed to download {url}\n     Error: {e}")
        raise


def download_all():
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print(" Script 02 — Downloading ASVspoof 2019 LA (~5 GB)")
    print("=" * 55)

    for f in ZENODO_FILES:
        dest = TMP_DIR / f["name"]
        print(f"\n  [{f['name']}]  ~{f['size_gb']} GB")
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print("  ✅ Already downloaded — skipping.")
            continue
        download_file(f["url"], dest, desc=f["name"])

    # Download protocol files
    proto_dest = TMP_DIR / "protocols.zip"
    print(f"\n  [protocols.zip]  ~1 MB")
    if not proto_dest.exists():
        download_file(PROTOCOL_URL, proto_dest, desc="protocols.zip")


def extract_all():
    print("\n  Extracting zip files...")
    for z in sorted(TMP_DIR.glob("*.zip")):
        print(f"    Extracting {z.name}...")
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(TMP_DIR)
    print("  ✅ Extraction complete.")


def parse_protocol_file(protocol_path: Path) -> dict[str, str]:
    """
    Parse an ASVspoof protocol file into {filename: label} mapping.
    Protocol format: SPEAKER_ID AUDIO_FILE ENVIRONMENT ATTACK_TYPE LABEL
    e.g.: LA_0069  LA_E_9999999  -  -  bonafide
    """
    labels = {}
    with open(protocol_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                filename = parts[1]  # e.g. LA_E_9999999
                label    = parts[4]  # bonafide or spoof
                labels[filename] = label
    return labels


def organise_by_protocol():
    """
    Use official protocol files to sort .flac files into real/ and fake/.
    This is more reliable than guessing from folder names.
    """
    real_dir = OUTPUT_DIR / "real"
    fake_dir = OUTPUT_DIR / "fake"
    meta_dir = OUTPUT_DIR / "meta"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Find all protocol files
    protocol_files = list(TMP_DIR.rglob("*.txt"))
    protocol_files = [p for p in protocol_files if "cm_" in p.name.lower()]

    if not protocol_files:
        print("  ⚠️  No protocol files found — falling back to folder-name sorting.")
        _fallback_organise()
        return

    # Build master label dict from all protocol files
    all_labels: dict[str, str] = {}
    for pf in protocol_files:
        all_labels.update(parse_protocol_file(pf))
        # Copy protocol files to meta/
        shutil.copy(pf, meta_dir / pf.name)

    print(f"  📋 Loaded {len(all_labels):,} labels from {len(protocol_files)} protocol file(s).")

    # Move .flac files according to labels
    moved_real = moved_fake = skipped = 0

    for flac_file in tqdm(list(TMP_DIR.rglob("*.flac")),
                          desc="  Organising", ncols=70):
        stem = flac_file.stem  # filename without extension
        label = all_labels.get(stem)

        if label == BONAFIDE_LABEL:
            shutil.move(str(flac_file), str(real_dir / flac_file.name))
            moved_real += 1
        elif label == SPOOF_LABEL:
            shutil.move(str(flac_file), str(fake_dir / flac_file.name))
            moved_fake += 1
        else:
            skipped += 1

    print(f"  ✅ Organised: {moved_real:,} real | {moved_fake:,} fake | {skipped} skipped")


def _fallback_organise():
    """Fallback: sort by 'bonafide' / 'spoof' in parent folder name."""
    real_dir = OUTPUT_DIR / "real"
    fake_dir = OUTPUT_DIR / "fake"
    moved_real = moved_fake = 0

    for flac in TMP_DIR.rglob("*.flac"):
        parts_lower = [p.lower() for p in flac.parts]
        if "bonafide" in parts_lower:
            shutil.move(str(flac), str(real_dir / flac.name))
            moved_real += 1
        elif "spoof" in parts_lower:
            shutil.move(str(flac), str(fake_dir / flac.name))
            moved_fake += 1

    print(f"  ✅ (Fallback) Organised: {moved_real:,} real | {moved_fake:,} fake")


def cleanup():
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
        print("  🧹 Temp directory cleaned up.")


def print_summary():
    real_count = len(list((OUTPUT_DIR / "real").glob("*.flac")))
    fake_count = len(list((OUTPUT_DIR / "fake").glob("*.flac")))

    print("\n" + "=" * 55)
    print(" ASVspoof 2019 LA — Download Summary")
    print("=" * 55)
    print(f"  Real (bonafide) : {real_count:,}")
    print(f"  Fake (spoof)    : {fake_count:,}")
    print(f"  Total           : {real_count + fake_count:,}")
    print(f"  Location        : {OUTPUT_DIR}")
    print("""
  Expected:
    Train — 2,580 bonafide | 22,800 spoof
    Dev   — 2,548 bonafide | 22,296 spoof
    Eval  — 7,355 bonafide | 63,882 spoof

  ✅ Ready for P2 audio feature extraction.
  Next: Run script_03_download_dfdc.py (requires kaggle.json)
""")


if __name__ == "__main__":
    download_all()
    extract_all()
    organise_by_protocol()
    cleanup()
    print_summary()
