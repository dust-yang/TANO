"""Export the fixed BD observations, reference labels and evaluation labels."""
import argparse
import json
from pathlib import Path

import numpy as np

WINDOW = 240
HISTORY = 90


def save(root, relative, **arrays):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def observations(src, dst, split, source, name, start, end):
    with np.load(src / 'semi-synthetic' / split / source, allow_pickle=False) as a:
        x, y = (a[key][start:end].astype(np.float32) for key in ('x', 'y'))
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f'Invalid observation: {source}')
    save(dst, Path('semi-synthetic') / split / name, x=x, y=y)


def prepare(src, dst):
    dst.mkdir(parents=True, exist_ok=False)
    refs = []
    for p in sorted((src / 'labels/DL').glob('*.npz')):
        with np.load(p, allow_pickle=False) as a:
            for i, d in zip(a['reference_window_index'], a['reference_tau_seconds']):
                refs.append((p.stem, int(i), int(a['window_start_idx'][i]), int(d)))
    if len(refs) != 37:
        raise ValueError('Expected 37 upstream reference windows.')
    selected = np.sort(np.random.default_rng(1).choice(len(refs), 20, replace=False))
    order = []
    for j in selected:
        rid, i, s, d = refs[j]
        name = f'{rid}_{i}'
        order.append(name)
        observations(src, dst, 'DL', f'{rid}.npz', f'{name}.npz', s-HISTORY, s+WINDOW)
        save(dst, Path('labels/DL') / f'{name}.npz', window_tau_steps=np.array([d]))

    counts, excluded = {}, []
    for split in ('UL_train', 'UL_test'):
        counts[split] = 0
        for p in sorted((src / 'labels' / split).glob('*.npz')):
            with np.load(p, allow_pickle=False) as a:
                starts, ends = a['window_start_idx'], a['window_end_idx_exclusive']
            if not len(starts):
                excluded.append(p.stem)
                continue
            if not (np.all(np.diff(starts) == WINDOW) and np.all(ends-starts == WINDOW) and starts[0] >= HISTORY):
                raise ValueError(f'Invalid window indices: {p}')
            observations(src, dst, split, p.name, p.name, starts[0]-HISTORY, ends[-1])
            counts[split] += len(starts)
            with np.load(src / 'GT' / split / p.name, allow_pickle=False) as a:
                if not np.array_equal(starts, a['window_start_idx']):
                    raise ValueError(f'Truth indices differ: {p}')
                truth = a['window_tau_seconds']
            save(dst, Path('evaluation/window_labels') / split / p.name, window_tau_steps=truth)
    manifest = dict(reference_order=order, counts=counts, excluded_empty=excluded,
                    reference_selection_seed=1, window=WINDOW, max_lag=HISTORY, sampling_seconds=1)
    expected = json.loads((Path(__file__).resolve().parent / 'manifest.json').read_text())
    if manifest != expected:
        raise ValueError('Export differs from the fixed BD manifest.')
    (dst / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


def compare(actual, reference):
    paths = {p.relative_to(actual) for p in actual.rglob('*.npz')}
    expected = {p.relative_to(reference) for p in reference.rglob('*.npz')}
    if paths != expected:
        raise ValueError('Export file sets differ.')
    for path in sorted(paths):
        with np.load(actual / path, allow_pickle=False) as a, np.load(reference / path, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise ValueError(f'Array keys differ: {path}')
            for key in a.files:
                if a[key].dtype != b[key].dtype or not np.array_equal(a[key], b[key]):
                    raise ValueError(f'Array differs: {path}:{key}')
    print(f'{len(paths)} NPZ files match the fixed dataset.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--compare', type=Path, help='Compare with the distributed fixed BD data.')
    args = p.parse_args()
    prepare(args.source, args.destination)
    if args.compare is not None:
        compare(args.destination, args.compare)
