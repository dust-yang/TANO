"""Export BD seed-1 labels from saved E1 annotations."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from dataio import ROOT, MAX_LAG, records, write_csv, dump


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(path, rs, split):
    rows = []
    with np.load(path, allow_pickle=False) as data:
        for r in rs:
            a = data[f'{r.rid}/actions']
            if a.shape != (r.count,) or not np.isfinite(a).all() or np.any((a < 0) | (a > MAX_LAG)):
                raise ValueError(f'Invalid actions: {r.rid}')
            v = np.floor(a + .5).astype(int)
            key = f'{r.rid}/probabilities'
            if key in data and not np.array_equal(data[key].argmax(1), v):
                raise ValueError(f'Inconsistent candidates: {r.rid}')
            rows.extend(dict(split=split, record_id=r.rid, window_idx=k, tau_steps=int(x)) for k, x in enumerate(v))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-npz', type=Path, default=ROOT/'results/TANO/bd/seed1/600_pre.npz')
    p.add_argument('--test-npz', type=Path, default=ROOT/'results/E1/bd/seed1/test.npz')
    p.add_argument('--output', type=Path, default=ROOT/'outputs/annotation_labels_bd')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    tr, te = records()
    train, test = export(a.train_npz, tr, 'train'), export(a.test_npz, te, 'test')
    path = a.output/'1/TANO.csv'
    path.parent.mkdir(parents=True)
    write_csv(path, train + test)
    dump(a.output/'manifest.json', {'1': {'TANO': {
        'sha256': sha(path), 'train_sha256': sha(a.train_npz), 'test_sha256': sha(a.test_npz),
        'process': 'bd', 'annotation_seed': 1, 'n_train': len(train), 'n_test': len(test)
    }}})
    print(path)


if __name__ == '__main__':
    main()
