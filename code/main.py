"""Train, annotate and evaluate TANO."""

import argparse
import os
from pathlib import Path

from settings import SEEDS, ROOT, fewshot_dir, model_paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('fewshot', 'train', 'evaluate', 'annotate'))
    p.add_argument('--process', required=True, choices=('tep', 'bd'))
    p.add_argument('--seed', type=int, choices=SEEDS, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path)
    p.add_argument('--models', type=Path, help='Directory of trained models')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--knowledge', type=Path)
    p.add_argument('--split', choices=('train', 'test', 'ul_test_seen', 'ul_test_unseen'), default='test')
    p.add_argument('--data-root', type=Path)
    p.add_argument('--fewshot-dir', type=Path)
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--epochs', type=int, default=100)
    a = p.parse_args()

    if a.data_root:
        os.environ['TANO_DATA_ROOT'] = str(a.data_root.resolve())
    if a.fewshot_dir:
        os.environ['TANO_FEWSHOT_DIR'] = str(a.fewshot_dir.resolve())

    if a.command == 'fewshot':
        from core import load_process_modules
        load_process_modules(a.process, a.threads)
        from fewshot_train import run_fewshot

        target = a.out or fewshot_dir(a.process, a.seed).parent
        if (target / 'fewshot').exists():
            raise FileExistsError(target / 'fewshot')
        run_fewshot(target, a.epochs, a.seed)
        return

    if a.command == 'train':
        from training import train_tano
        train_tano(a.process, a.seed, a.threads, a.out, diagnostics=a.diagnostics)
        return

    from inference import annotate, save_annotations, labels
    from fewshot import fewshot_scores
    from evaluate import metrics, truth, write_rows

    ck, knowledge = a.checkpoint, a.knowledge
    if ck is None:
        ck, default_knowledge = model_paths(a.process, a.seed, a.models)
        knowledge = knowledge or default_knowledge

    records, result = annotate(a.process, a.seed, ck, knowledge, a.split, threads=a.threads)
    out = a.out or ROOT / 'results' / a.process / f'seed{a.seed}' / a.split
    save_annotations(out / 'TANO.npz', result, a.diagnostics)

    rs, fs = fewshot_scores(a.process, a.seed, a.split, a.threads)
    import numpy as np
    fewshot_labels = {r.rid: fs[r.rid].argmax(1) for r in rs}
    np.savez_compressed(out / 'Few-shot.npz', **fewshot_labels)

    if a.command == 'evaluate':
        y = truth(a.process, records, 'train' if a.split == 'train' else 'test')
        rows = [
            dict(method='Few-shot', **metrics(fewshot_labels, y)),
            dict(method='TANO', **metrics(labels(result), y)),
        ]
        write_rows(out / 'metrics.csv', rows)
        for row in rows:
            print(row)


if __name__ == '__main__':
    main()
