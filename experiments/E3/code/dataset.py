from dataclasses import dataclass
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[3] / 'data' / 'tep' / 'ARX'
MAX_LAG = 25
WINDOW = 100

RECORD_ORDER = {'ul_train_seen': ('Mode1_cont_R03_seed61303', 'Mode2_cont_R03_seed62303', 'Mode1_cont_R01_seed61101', 'Mode4_cont_R01_seed64101', 'Mode4_cont_R02_seed64202', 'Mode5_cont_R03_seed65303', 'Mode5_cont_R02_seed65202', 'Mode4_cont_R03_seed64303', 'Mode2_cont_R02_seed62202', 'Mode1_cont_R02_seed61202', 'Mode5_cont_R01_seed65101', 'Mode2_cont_R01_seed62101', 'Mode3_cont_R01_seed63101', 'Mode3_cont_R02_seed63202', 'Mode3_cont_R03_seed63303'), 'ul_test_seen': ('Mode5_cont_R04_seed65404', 'Mode3_cont_R04_seed63404', 'Mode4_cont_R04_seed64404', 'Mode1_cont_R04_seed61404', 'Mode2_cont_R04_seed62404'), 'ul_test_unseen': ('Mode6_cont_R04_seed66404',)}

@dataclass(frozen=True)
class Record:
    rid: str
    x: np.ndarray
    y: np.ndarray

    @property
    def count(self):
        return (len(self.x) - MAX_LAG) // WINDOW


def visible_records(split):
    folder = 'UL_train' if split == 'ul_train_seen' else 'UL_test'
    records = []
    for rid in RECORD_ORDER[split]:
        with np.load(DATA / 'semi-synthetic' / folder / (rid + '.npz'), allow_pickle=False) as a:
            x, y = (np.asarray(a[k], dtype=np.float32).copy() for k in ('x', 'y'))
        if x.ndim != 1 or x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f'Invalid observations: {rid}')
        records.append(Record(rid, x, y))
    return records


def load_window_truth(rid, split):
    with np.load(DATA / 'evaluation' / 'window_labels' / split / (rid + '.npz'), allow_pickle=False) as a:
        return np.asarray(a['window_tau_steps'], dtype=np.int64).copy()


def window(record, index):
    if not 0 <= index < record.count:
        raise IndexError(index)
    start = index * WINDOW
    return record.x[start:start+MAX_LAG+WINDOW].copy(), record.y[start+MAX_LAG:start+MAX_LAG+WINDOW].copy()
