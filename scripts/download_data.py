"""Verify source bytes before replacing the local snapshot."""

import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np

base = "https://huggingface.co/datasets/DeveloperMindset123/CMAPSS_Jet_Engine_Simulated_Data/resolve/main/"
dest = Path("data/processed")
dest.mkdir(exist_ok=True, parents=True)
manifest = dest / "manifest.json"
old = json.loads(manifest.read_text()) if manifest.exists() else {}
records = {}
arrays = {}
for key in ["train", "test", "RUL"]:
    name = key + "_FD001.txt"
    path = Path("data/raw") / name
    path.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--max-time",
            "120",
            base + name,
            "-o",
            str(path),
        ],
        check=True,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if key in old and old[key]["sha256"] != digest:
        raise ValueError(f"Source changed: {name}")
    a = np.loadtxt(path)
    arrays[key] = a
    records[key] = {
        "url": base + name,
        "sha256": digest,
        "shape": a.shape,
        "retrieved": str(date.today()),
    }
    print(key, a.shape)
np.savez_compressed(dest / "fd001.npz", **arrays)
manifest.write_text(json.dumps(records, indent=2))
