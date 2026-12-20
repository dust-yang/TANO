"""TANO training settings and paths."""
from __future__ import annotations

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 11, 101, 1001, 2026)

# Training schedule.
UPDATES = 600
INTERVAL = 100
WARM = 174
LOCAL_REFRESH = 87
DYN_REFRESH = 174
GAMMA = 0.95

# Bounded dynamic assistance: z_L + alpha * clip(z_D, low, high).
DYNAMIC_WEIGHT = 0.25
DYNAMIC_LOW = -1.0
DYNAMIC_HIGH = 0.0

RESULTS_DIR = ROOT / 'results'
FINAL_TANO_RUNS = ROOT / 'results' / 'TANO'


def fewshot_dir(process: str, seed: int) -> Path:
    if os.environ.get('TANO_FEWSHOT_DIR'):
        return Path(os.environ['TANO_FEWSHOT_DIR'])
    return RESULTS_DIR / 'fewshot' / process / f'seed{seed}' / 'fewshot'


def final_tano_run_dir(process: str, seed: int) -> Path:
    return FINAL_TANO_RUNS / process / f'seed{seed}'


def model_paths(process, seed, models=None, variant='TANO'):
    if models is None:
        folder = final_tano_run_dir(process, seed) if variant == 'TANO' else RESULTS_DIR / 'E2' / process / f'seed{seed}' / variant
        return folder / '600_pre.pt', folder / '500_models.pt'
    base = Path(models) / process / f'seed{seed}'
    folder = base / variant
    if not folder.exists() and variant == 'TANO':
        folder = base
    knowledge = folder / '500_models.pt'
    if not knowledge.exists():
        knowledge = base / 'knowledge' / '500_models.pt'
    return folder / '600_pre.pt', knowledge


def protocol() -> dict:
    return {
        'method': 'TANO',
        'seeds': list(SEEDS),
        'schedule': {
            'updates': UPDATES,
            'interval': INTERVAL,
            'warm': WARM,
            'local_refresh': LOCAL_REFRESH,
            'dyn_refresh': DYN_REFRESH,
        },
        'rl': {
            'gamma': GAMMA,
            'main_batch': 64,
            'aux_batch': 12,
            'collect_period': 25,
            'exploration_rate': 0.1,
            'action_grid_nodes': 5,
        },
        'fusion': {
            'name': 'bounded dynamic assistance',
            'alpha': DYNAMIC_WEIGHT,
            'dynamic_clip': [DYNAMIC_LOW, DYNAMIC_HIGH],
            'score': 'scale * (z_L + 0.25 * clip(z_D, -1, 0))',
            'used_for': ['prior', 'exploration', 'history_features',
                         'state prior channel', 'relation reward'],
            'calibration': 'unclipped combined score for scale and temperature',
        },
        'knowledge': {
            'local': 'HyRSM++ inherited encoder + shared 24->1 linear head; '
                     'direct-reference CE + reliable-anchor CE',
            'dynamic': 'independent candidate-conditioned sLSTM response predictor',
            'knowledge_refreshes': [0, 100, 200, 300, 400, 500],
            'final_actor_snapshot': '600_pre',
        },
        'candidate_features': {
            'with_dynamic_dim': 72,
            'local_only_dim': 47,
            'with_dynamic': '[unit(h_L), unit(h_D), dl, dd]',
            'local_only': '[unit(h_L), dl]',
        },
        'fewshot_baseline': {
            'model': 'HyRSM++ few-shot primary member',
            'cache': 'results/fewshot/<process>/seed<seed>/fewshot',
        },
    }
