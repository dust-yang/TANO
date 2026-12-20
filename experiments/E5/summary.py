"""Unseen operating-condition results for TEP and BD."""
import argparse
import csv
import json
from pathlib import Path
from settings import ROOT, SEEDS

def summarize_unseen(process, e1, runs, seeds, threads=1):
    """Evaluate only held-out conditions, using frozen predictions."""
    from collections import defaultdict
    import numpy as np
    from core import load_process_modules
    from evaluate import metrics, truth, write_rows, summary

    ds = load_process_modules(process, threads).ds
    records = ds.visible_records('ul_test_seen') + ds.visible_records('ul_test_unseen')
    target = truth(process, records)
    groups = defaultdict(list)
    metadata = {}
    if process == 'bd':
        split = json.loads((ds.DATA / 'group_split.json').read_text(encoding='utf8'))
        with (ds.DATA / 'segments.csv').open(newline='', encoding='utf8') as f:
            for row in csv.DictReader(f):
                rid = row['segment_id']
                if rid not in target:
                    continue
                key = (row['mixture'], row['operating_point'])
                if row['role'] != 'UL_test' or split.get('/'.join(key)) != 'UL_test':
                    raise ValueError(f'{rid}: not an independent test condition')
                groups[key].append(rid)
        expected = {k for k, v in split.items() if v == 'UL_test'}
        if {'/'.join(k) for k in groups} != expected:
            raise ValueError('BD test operating points differ from group_split.json')
        groups = {f'g{i}': sorted(groups[k]) for i, k in enumerate(sorted(groups), 1)}
        metadata = {f'g{i}': dict(mixture=k.split('/')[0], operating_point=k.split('/')[1])
                    for i, k in enumerate(sorted(expected), 1)}
    else:
        for r in records:
            groups[f'Mode{r.mode}'].append(r.rid)
        if set(groups) != {f'Mode{i}' for i in range(1, 7)}:
            raise ValueError('Expected six TEP test modes')
    ids = [rid for group in groups.values() for rid in group]
    if len(ids) != len(set(ids)) or set(ids) != set(target):
        raise ValueError('Test records must occur exactly once across conditions')

    def read_predictions(path, selected, actions):
        pred = {}
        with np.load(path, allow_pickle=False) as z:
            for rid in selected:
                v = z[f'{rid}/actions' if actions else rid]
                if (v.shape != target[rid].shape or not np.isfinite(v).all()):
                    raise ValueError(f'{path}: invalid prediction for {rid}')
                p = np.floor(v + .5).astype(int) if actions else v.astype(int)
                if (p < 0).any() or (p > ds.MAX_LAG).any() or (not actions and not np.array_equal(v, p)):
                    raise ValueError(f'{path}: invalid candidate index for {rid}')
                pred[rid] = p
        return pred

    rows, overall = [], []
    metric_names = ('acc', 'mae', 'rmse', 'within1', 'within2', 'delta_mae')
    out = runs / process
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        preds = {'Few-shot': {}, 'TANO': {}}
        if process == 'bd':
            fp = e1 / 'bd' / f'seed{seed}' / 'test.npz'
            preds['TANO'] = read_predictions(fp, ids, True)
            fewshot = fp.with_name('test_fewshot.npz')
            if fewshot.exists():
                preds['Few-shot'] = read_predictions(fewshot, ids, False)
            else:
                from fewshot import fewshot_scores
                _, scores = fewshot_scores('bd', seed, 'test', threads=threads)
                if set(scores) != set(ids):
                    raise ValueError('Few-shot record list differs from E1 test set')
                preds['Few-shot'] = {rid: scores[rid].argmax(1) for rid in ids}
            # Check the original E1 metrics, when the run table is available.
            csv_path = e1 / 'bd/test/runs.csv'
            if csv_path.exists():
                with csv_path.open(newline='', encoding='utf8') as f:
                    original = {r['method']: r for r in csv.DictReader(f) if int(r['seed']) == seed}
                for method, pred in preds.items():
                    actual = metrics(pred, target)
                    if method not in original or any(not np.isclose(actual[k], float(original[method][k]), rtol=1e-6, atol=1e-6) for k in metric_names):
                        raise ValueError(f'E1 mismatch: BD seed{seed} {method}')
        else:
            for group, selected in groups.items():
                mode = int(group.removeprefix('Mode'))
                base = runs / 'tep' / f'mode{mode}' / f'seed{seed}' / 'evaluation'
                for method in preds:
                    preds[method].update(read_predictions(base / f'{method}.npz', selected, method == 'TANO'))
        for method, pred in preds.items():
            sub = []
            for group, selected in groups.items():
                m = metrics(pred, {rid: target[rid] for rid in selected})
                sub.append(m)
                rows.append(dict(process=process, seed=seed, group=group, condition='Unseen',
                                 method=method, **metadata.get(group, {}), records=len(selected), **m))
            overall.append(dict(process=process, seed=seed, method=method, weighting='pooled', **metrics(pred, target)))
            overall.append(dict(process=process, seed=seed, method=method, weighting='equal_condition',
                                n=sum(r['n'] for r in sub),
                                **{k: float(np.mean([r[k] for r in sub])) for k in metric_names}))
        print(f'E5 {process} seed{seed}: {len(groups)} unseen conditions', flush=True)
    write_rows(out / 'runs.csv', rows)
    agg = summary(rows, group=('process', 'group', 'condition', 'method'))
    for row in agg:
        row.update(metadata.get(row['group'], {}), records=len(groups[row['group']]),
                   n=sum(len(target[rid]) for rid in groups[row['group']]))
    write_rows(out / 'summary.csv', agg)
    write_rows(out / 'overall.csv', overall)
    write_rows(out / 'overall_summary.csv', summary(overall, group=('process', 'weighting', 'method')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--process', choices=('tep','bd'), required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--e1', type=Path, default=ROOT/'results/E1')
    p.add_argument('--runs', type=Path, default=ROOT/'results/E5')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    summarize_unseen(a.process, a.e1, a.runs, a.seeds, a.threads)

if __name__ == '__main__':
    main()
