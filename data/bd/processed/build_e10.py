"""Construct the BD dataset from the source archive."""

import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import nbinom

from prepare_dataset import HISTORY, WINDOW, prepare, save


ROOT = 'Batch_Distillation/'
MODELS = {'E10': (11, 11.55)}


def load(archive, name):
    with np.load(BytesIO(archive.read(ROOT + name)), allow_pickle=False) as arrays:
        return dict(arrays)


def kernel(order, mean):
    if mean == 0:
        return np.ones(1)
    p = order / (order + mean)
    end = int(nbinom.ppf(1 - 1e-10, order, p))
    q = nbinom.pmf(np.arange(end + 1), order, p)
    return q / q.sum()


def steady_filter(x, q):
    padded = np.pad(x, (len(q) - 1, 0), mode='edge')
    return np.convolve(padded, q, mode='valid')


def response(x, starts, d, q):
    t = np.arange(len(x))
    indices = np.maximum(np.searchsorted(starts, t, side='right') - 1, 0)
    sample_delays = d[indices] if len(d) else 0
    delayed = x[np.maximum(t - sample_delays, 0)]
    return steady_filter(delayed, q)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def build(archive, output, source_hash):
    outputs = {name: output / 'datasets' / name / 'full' for name in MODELS}
    for path in outputs.values():
        path.mkdir(parents=True)
    kernels = {name: kernel(*config) for name, config in MODELS.items()}
    metadata = list(csv.DictReader(StringIO(archive.read(ROOT + 'results/segments.csv').decode('utf-8-sig'))))
    roles = {}
    for row in metadata:
        role, rid = row['role'], row['segment_id']
        group = (row['mixture'], row['operating_point'])
        if roles.setdefault(group, role) != role:
            raise ValueError(f'Operating point spans roles: {group}')
        name = f'{role}/{rid}.npz'
        obs = load(archive, 'semi-synthetic/' + name)
        labels = load(archive, 'labels/' + name)
        orig = load(archive, 'GT/' + name)
        starts, ends = (labels[k] for k in ('window_start_idx', 'window_end_idx_exclusive'))
        d = orig['window_tau_seconds']
        x = obs['x']
        if (len(starts) != len(d) or not np.array_equal(starts, orig['window_start_idx'])
                or not np.array_equal(ends, orig['window_end_idx_exclusive']) or np.any(ends-starts != WINDOW)
                or np.any(np.diff(starts) != WINDOW) or np.any(ends > len(x))
                or np.any((d < 0) | (d > HISTORY)) or not np.isfinite(x).all()):
            raise ValueError(f'Invalid source record: {name}')
        if role == 'DL' and not np.array_equal(d[labels['reference_window_index']], labels['reference_tau_seconds']):
            raise ValueError(f'Reference labels do not match the scheduled shifts: {name}')
        for model, q in kernels.items():
            y = response(x, starts, d, q).astype(np.float32)
            save(outputs[model], Path('semi-synthetic') / name, **dict(obs, y=y))
            label_path = outputs[model] / 'labels' / name
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_bytes(archive.read(ROOT + 'labels/' + name))
            save(outputs[model], Path('GT') / name, window_start_idx=starts,
                 window_end_idx_exclusive=ends, window_tau_seconds=d)

    for model, path in outputs.items():
        order, mean = MODELS[model]
        q = kernels[model]
        kernel_meta = dict(model=model, stages=order, pole=mean/(mean+order), mean_seconds=mean,
                           peak_seconds=int(q.argmax()), q99_seconds=int(np.searchsorted(q.cumsum(), .99)),
                           weight_after_120=float(q[120:].sum()), kernel=q.tolist())
        manifest = dict(kernel=kernel_meta, source_sha256=source_hash, noise_sd=0.0,
                        label='injected pure input delay; original integer trajectory in seconds',
                        initialization='first available delay and constant input prehistory; '
                                       'zero delay for the record without any complete window')
        write_json(path / 'construction.json', manifest)
        (path / 'group_split.json').write_bytes(archive.read(ROOT + 'results/group_split.json'))
        (path / 'labels/manifest.json').write_bytes(archive.read(ROOT + 'labels/manifest.json'))
        processed = path.with_name('processed')
        prepare(path, processed)
        write_json(processed / 'construction.json', manifest)
        (processed/'segments.csv').write_bytes(archive.read(ROOT+'results/segments.csv'))
        (processed/'group_split.json').write_bytes(archive.read(ROOT+'results/group_split.json'))
        print(f'Exported {model}: full 37 references; model-ready subset of 20', flush=True)
    return kernels, outputs, metadata


if __name__ == '__main__':
    p=argparse.ArgumentParser(description='Construct BD E10 from the original semi-synthetic archive')
    p.add_argument('--archive',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    with ZipFile(a.archive) as archive:
        build(archive,a.out,hashlib.sha256(a.archive.read_bytes()).hexdigest())
