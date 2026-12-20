"""Read TEP observations and labels from the public dataset layout."""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TEP_DATA", ROOT / "data" / "tep" / "ARX"))
OBSERVATIONS = DATA / "semi-synthetic"
DL_LABELS = DATA / "labels" / "DL"
WINDOW_LABELS = DATA / "evaluation" / "window_labels"
MAX_LAG = 25
WINDOW = 100
STEP_MINUTES = 0.6
CANDIDATES = np.arange(MAX_LAG + 1)


def compute_device():
    import torch
    name = os.environ.get("TANO_DEVICE", "auto")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return torch.device(name)


# Fixed record order for reproducible sampling.
RECORD_ORDER = {
    "dl_train": ('Mode3_ref_R04_seed73404', 'Mode5_ref_R02_seed75202', 'Mode3_ref_R02_seed73202', 'Mode2_ref_R02_seed72202', 'Mode1_ref_R03_seed71303', 'Mode4_ref_R03_seed74303', 'Mode5_ref_R01_seed75101', 'Mode4_ref_R01_seed74101', 'Mode5_ref_R03_seed75303', 'Mode4_ref_R04_seed74404', 'Mode1_ref_R01_seed71101', 'Mode2_ref_R03_seed72303', 'Mode1_ref_R02_seed71202', 'Mode3_ref_R03_seed73303', 'Mode4_ref_R02_seed74202', 'Mode2_ref_R04_seed72404', 'Mode3_ref_R01_seed73101', 'Mode5_ref_R04_seed75404', 'Mode2_ref_R01_seed72101', 'Mode1_ref_R04_seed71404'),
    "ul_train_seen": ('Mode1_cont_R03_seed61303', 'Mode2_cont_R03_seed62303', 'Mode1_cont_R01_seed61101', 'Mode4_cont_R01_seed64101', 'Mode4_cont_R02_seed64202', 'Mode5_cont_R03_seed65303', 'Mode5_cont_R02_seed65202', 'Mode4_cont_R03_seed64303', 'Mode2_cont_R02_seed62202', 'Mode1_cont_R02_seed61202', 'Mode5_cont_R01_seed65101', 'Mode2_cont_R01_seed62101', 'Mode3_cont_R01_seed63101', 'Mode3_cont_R02_seed63202', 'Mode3_cont_R03_seed63303'),
    "ul_test_seen": ('Mode5_cont_R04_seed65404', 'Mode3_cont_R04_seed63404', 'Mode4_cont_R04_seed64404', 'Mode1_cont_R04_seed61404', 'Mode2_cont_R04_seed62404'),
    "ul_test_unseen": ('Mode6_cont_R04_seed66404',),
}


@dataclass(frozen=True)
class Record:
    rid: str
    x: np.ndarray
    y: np.ndarray
    source: str
    mode: int | None = None

    @property
    def count(self) -> int:
        return (len(self.x) - MAX_LAG) // WINDOW


def load_observation(path: Path | str, source: str = "external") -> Record:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if not {"x", "y"}.issubset(data.files):
            raise ValueError(f"{path.name}: missing x/y arrays")
        x = np.asarray(data["x"], dtype=np.float32).copy()
        y = np.asarray(data["y"], dtype=np.float32).copy()
        mode = int(data["mode"]) if "mode" in data.files else None
        if "valid_history" in data.files:
            valid = np.asarray(data["valid_history"], dtype=bool)
            if valid.shape != x.shape:
                raise ValueError(f"{path.name}: invalid valid_history shape")

    if x.ndim != 1 or x.shape != y.shape or len(x) < MAX_LAG + WINDOW:
        raise ValueError(f"{path.name}: expected aligned 1-D x/y with at least 125 samples")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{path.name}: non-finite observation")
    return Record(path.stem, x, y, source, mode)


def _files(split: str) -> list[Path]:
    if (DATA / "split.json").exists():
        import json
        order = json.loads((DATA / "split.json").read_text())["records"]
        folder = {"dl_train":"DL", "ul_train_seen":"UL_train", "ul_test_seen":"UL_test", "ul_test_unseen":"UL_test", "ul_unused":"UL_unused"}[split]
        return [DATA / "semi-synthetic" / folder / (rid + ".npz") for rid in order.get(split, [])]
    mapping = {
        "dl_train": ("DL", range(1, 6)),
        "ul_train_seen": ("UL_train", range(1, 6)),
        "ul_test_seen": ("UL_test", range(1, 6)),
        "ul_test_unseen": ("UL_test", (6,)),
        "ul_unused": ("UL_unused", (6,)),
    }
    if split not in mapping:
        raise ValueError(f"Unknown data split: {split}")
    folder, modes = mapping[split]
    files = sorted((OBSERVATIONS / folder).glob("*.npz"))
    selected = [
        path for path in files
        if load_observation(path, split).mode in modes
    ]
    by_stem = {path.stem: path for path in selected}
    if split in RECORD_ORDER:
        order = RECORD_ORDER[split]
        if set(order) != set(by_stem):
            raise ValueError(f"{split}: record list differs from the TEP experiment")
        return [by_stem[stem] for stem in order]
    return selected


def visible_records(split: str) -> list[Record]:
    return [load_observation(path, split) for path in _files(split)]


def reference_labels() -> list[dict]:
    labels = []
    for path in _files("dl_train"):
        label_path = DL_LABELS / path.name
        with np.load(label_path, allow_pickle=False) as data:
            delay = int(data["window_tau_steps"][0])
        labels.append({"id": path.stem, "tau_steps": delay})
    return labels


def load_window_truth(record_id: str, split: str) -> np.ndarray:
    if split not in {"UL_train", "UL_test", "UL_unused"}:
        raise ValueError(f"Truth is not available for split: {split}")
    path = WINDOW_LABELS / split / f"{record_id}.npz"
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["window_tau_steps"], dtype=np.int64).copy()


def window(record: Record, index: int) -> tuple[np.ndarray, np.ndarray]:
    if not 0 <= index < record.count:
        raise IndexError(index)
    start = index * WINDOW
    return (
        record.x[start : start + MAX_LAG + WINDOW].copy(),
        record.y[start + MAX_LAG : start + MAX_LAG + WINDOW].copy(),
    )


def check_data(require_truth: bool = False) -> None:
    import json
    manifest = json.loads((DATA / "dataset_manifest.json").read_text())
    for key, value in {"sampling_interval_seconds": 36, "output_window_samples": 100,
                       "preceding_input_samples": 25}.items():
        if manifest[key] != value:
            raise ValueError(f"Unexpected {key}")
    for split, count, windows in (("dl_train", 20, 20), ("ul_train_seen", 15, 1065),
                                  ("ul_test_seen", 5, 355), ("ul_test_unseen", 1, 71),
                                  ("ul_unused", 3, 213)):
        records = visible_records(split)
        if len(records) != count or sum(r.count for r in records) != windows:
            raise ValueError(f"Unexpected record/window count: {split}")
        if require_truth and split != "dl_train":
            folder = {"ul_train_seen": "UL_train", "ul_test_seen": "UL_test",
                      "ul_test_unseen": "UL_test", "ul_unused": "UL_unused"}[split]
            for record in records:
                labels = load_window_truth(record.rid, folder)
                if labels.shape != (record.count,) or not np.all((labels >= 0) & (labels <= MAX_LAG)):
                    raise ValueError(f"Invalid evaluation labels: {record.rid}")
    labels = reference_labels()
    if len(labels) != 20 or any(not 0 <= r["tau_steps"] <= MAX_LAG for r in labels):
        raise ValueError("Invalid reference labels")
    print(f"Data check passed: {DATA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate the TEP dataset")
    parser.add_argument("--check", action="store_true", help="validate observations and reference labels")
    parser.add_argument("--require-truth", action="store_true", help="also validate evaluation labels")
    args = parser.parse_args()
    check_data(args.require_truth)
