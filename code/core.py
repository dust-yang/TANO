"""TANO model and knowledge learning."""
from __future__ import annotations

import csv
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from torch.nn import functional as F

from settings import DYNAMIC_WEIGHT, DYNAMIC_HIGH, DYNAMIC_LOW, ROOT, SEEDS, fewshot_dir

_LOADED = None
_LOADED_PROCESS = None


def load_process_modules(process: str, threads: int = 4) -> SimpleNamespace:
    """Import the process-specific core modules after setting dataset paths."""
    global _LOADED, _LOADED_PROCESS
    if process not in ('tep', 'bd'):
        raise ValueError(f'Unknown process: {process}')
    if _LOADED is not None and _LOADED_PROCESS != process:
        raise RuntimeError('One Python process cannot load both TEP and BD modules; '
                           'run each process in a separate invocation.')
    data_dir = ROOT / 'data' / process
    os.environ.update(
        TANO_DEVICE='cpu',
        TEP_DATA=os.environ.get('TANO_DATA_ROOT', str(data_dir / 'ARX')),
        TANO_BD_DATA=os.environ.get('TANO_DATA_ROOT', str(data_dir / 'processed')),
        CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS='1',
    )
    code_dir = str(ROOT / 'code' / process)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import dataset as ds
    import dynamic as dyn
    import hyrsm
    import local_model
    import train as tr
    import unirl as rl
    torch.set_num_threads(threads)
    _LOADED = SimpleNamespace(process=process, ds=ds, hyrsm=hyrsm, tr=tr,
                              dyn=dyn, unirl=rl, local_model=local_model)
    _LOADED_PROCESS = process
    return _LOADED


def norm(s):
    return s - s.max(axis=1, keepdims=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def gap(scores):
    v = np.concatenate([np.asarray(s) for s in scores])
    r = np.sort(v, axis=1)
    g = float(np.median(r[:, -1] - r[:, -2]))
    if not np.isfinite(g) or g < 1e-9:
        raise ValueError('Degenerate score gap')
    return g


def training_guard():
    """Forbid opening evaluation / test splits during training."""
    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            q = os.fsdecode(args[0]).replace('\\', '/').lower()
            if any('/' + x + '/' in q for x in ('evaluation', 'ul_test', 'ul_unused')):
                raise PermissionError('Test access during training: ' + q)
    sys.addaudithook(hook)


class Local(nn.Module):
    """Local relation model: HyRSM++ encoder + shared 24->1 linear head."""

    def __init__(self, hyrsm, seed, teacher):
        super().__init__()
        self.backbone = hyrsm.build_model(seed)
        self.backbone.load_state_dict(teacher['model_state_dict'], strict=True)
        for name, param in self.backbone.named_parameters():
            if not name.startswith('encoder.'):
                param.requires_grad_(False)
        self.head = nn.Linear(24, 1, bias=False)
        self.register_buffer('mean', torch.zeros(24))
        self.register_buffer('std', torch.ones(24))

    def features(self, x):
        h = self.backbone.encoder(x)
        pooled = h.mean(1)
        return h, (pooled - self.mean) / self.std / np.sqrt(24)

    def forward(self, x):
        h, z = self.features(x)
        return self.head(z).squeeze(-1), z, h.mean(1)


class TanoRuntime:
    """Data and model state for one process and seed."""

    def __init__(self, process: str, seed: int, threads: int = 4):
        if seed not in SEEDS:
            raise ValueError(f'Seed {seed} is not in the seed list {SEEDS}')
        self.process = process
        self.seed = seed
        self.threads = threads
        self.m = load_process_modules(process, threads)
        self.ds, self.hyrsm, self.tr = self.m.ds, self.m.hyrsm, self.m.tr
        self.dyn, self.rl = self.m.dyn, self.m.unirl
        self.N = self.ds.MAX_LAG + 1
        torch.manual_seed(seed)

        self.FS = fewshot_dir(process, seed)
        ck = self.FS / f'checkpoints/hyrsm_seed{seed}.pt'
        if not ck.exists():
            raise FileNotFoundError(ck)
        self.teacher = torch.load(ck, map_location='cpu', weights_only=True)
        if process == 'bd':
            self.ds.TOKENS = int(self.teacher['model_state_dict']['encoder.position'].shape[1])
            self.hyrsm.TOKENS = self.ds.TOKENS

        self.refs = {r.rid: r for r in self.ds.visible_records('dl_train')}
        self.ul = self.ds.visible_records('ul_train_seen')
        self.labels = {q['id']: int(q['tau_steps'])
                       for q in self.ds.reference_labels()}
        config = json.loads((self.FS / 'config.json').read_text(encoding='utf8'))
        self.held = set(config['held_dl'])
        assert 1 <= len(self.held) < len(self.refs) and self.held <= self.refs.keys()
        assert config['primary_seed'] == seed
        self.anchors = {}
        with (self.FS / 'ul_train_anchors.csv').open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                key = (r['record_id'], int(r['window_idx']))
                assert key not in self.anchors
                self.anchors[key] = int(r['tau_steps'])
        assert all(rid in {r.rid for r in self.ul} for rid, k in self.anchors)
        self.scaler = self.teacher['scaler']
        ref_order = self.teacher['refs']
        assert set(q['id'] for q in ref_order) == set(self.refs)
        self.direct = [q for q in ref_order if q['id'] not in self.held]
        assert self.direct
        self.anch = [(next(r for r in self.ul if r.rid == rid), k, d)
                     for (rid, k), d in self.anchors.items()]
        self.static = self.tr.prepare_static_features(self.ul)
        self.records_all = self.ul + [self.refs[rid] for rid in sorted(self.held)]

    def inputs(self, rec, k):
        return self.hyrsm.candidate_pairs(*self.ds.window(rec, k), range(self.N), self.scaler)

    def fit_head(self, m):
        m.eval()
        features, target = [], []
        with torch.inference_mode():
            for q in self.direct:
                x = self.inputs(self.refs[q['id']], 0)
                h = m.backbone.encoder(x).mean(1)
                features.append(h.numpy())
                target.append(q['tau_steps'])
        features = np.stack(features).astype(np.float64)
        y = np.asarray(target, dtype=int)
        mean = features.mean((0, 1))
        std = np.maximum(features.std((0, 1)), 1e-6)
        z = (features - mean) / std / np.sqrt(24)

        def func(w):
            values = z @ w
            lse = logsumexp(values, axis=1)
            pr = np.exp(values - lse[:, None])
            pr[np.arange(len(y)), y] -= 1
            return (float((lse - values[np.arange(len(y)), y]).mean() + .005 * w @ w),
                    np.einsum('nc,ncd->d', pr, z) / len(y) + .01 * w)

        opt = minimize(func, np.zeros(24), jac=True, method='L-BFGS-B',
                       options={'maxiter': 200})
        with torch.no_grad():
            m.mean.copy_(torch.from_numpy(mean).float())
            m.std.copy_(torch.from_numpy(std).float())
            m.head.weight.copy_(torch.from_numpy(opt.x).float().view(1, -1))

    @torch.inference_mode()
    def lencode(self, model, records):
        model.eval()
        result = {}
        for r in records:
            s, z, h = [], [], []
            for k in range(0, r.count, 2):
                x = torch.cat([self.inputs(r, i)
                               for i in range(k, min(k + 2, r.count))], 0)
                ss, zz, hh = model(x)
                s.append(ss.numpy().reshape(-1, self.N))
                z.append(zz.numpy().reshape(-1, self.N, 24))
                h.append(hh.numpy().reshape(-1, self.N, 24))
            result[r.rid] = (np.concatenate(s), np.concatenate(z), np.concatenate(h))
        return result

    def dcache(self, records):
        R = self.m.local_model.R
        result = {}
        ds = self.ds
        for r in records:
            starts = ds.MAX_LAG + ds.WINDOW * np.arange(r.count, dtype=np.int64)[:, None, None]
            localstart = ds.WINDOW * np.arange(r.count, dtype=np.int64)[:, None, None]
            delays = np.arange(self.N, dtype=np.int64)[None, :, None]
            offsets = np.arange(-R, ds.WINDOW, dtype=np.int64)[None, None, :]
            xi0 = starts + offsets - delays
            xi = np.clip(xi0, 0, len(r.x) - 1)
            yi = np.clip(starts + offsets - 1, 0, len(r.y) - 1)
            xv = r.x[xi].astype('f')
            yv = np.broadcast_to(r.y[yi].astype('f'), xv.shape).copy()
            invalidx = (offsets < 0) & ((offsets < -ds.MAX_LAG) | (xi0 < localstart))
            invalidy = (offsets < 0) & (yi < localstart)
            xv[np.broadcast_to(invalidx, xv.shape)] = 0
            yv[np.broadcast_to(invalidy, yv.shape)] = 0
            x = np.stack([xv, yv], axis=2)
            y = np.stack([r.y[ds.MAX_LAG + ds.WINDOW * k:
                              ds.MAX_LAG + ds.WINDOW * (k + 1)] for k in range(r.count)])
            result[r.rid] = (torch.from_numpy(x), torch.from_numpy(y.astype('f')))
        return result

    @torch.inference_mode()
    def dencode(self, model, records, cache):
        model.eval()
        ret = {}
        for r in records:
            x, y = cache[r.rid]
            scores, emb = [], []
            for i in range(0, r.count, 2):
                yy = y[i:i + 2].repeat_interleave(self.N, dim=0)
                v = model.components(x[i:i + 2].flatten(0, 1), yy)
                scores.append(v[3].numpy().reshape(-1, self.N))
                emb.append(v[5].numpy().reshape(-1, self.N, 24))
            ret[r.rid] = (np.concatenate(scores), np.concatenate(emb))
        return ret

    def train_local(self, m, opt, steps, ar, dr):
        m.train()
        losses = []
        for _ in range(steps):
            if self.anch:
                r, k, d = self.anch[int(ar.integers(len(self.anch)))]
            q = self.direct[int(dr.integers(len(self.direct)))]
            if self.anch:
                s, _, _ = m(self.inputs(r, k))
                l1 = F.cross_entropy(s[None], torch.tensor([d]))
            else:
                l1 = torch.zeros(())
            z, _, _ = m(self.inputs(self.refs[q['id']], 0))
            l2 = F.cross_entropy(z[None], torch.tensor([q['tau_steps']]))
            loss = l1 + l2
            if not torch.isfinite(loss):
                raise FloatingPointError('Local loss nonfinite')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(m.parameters()), 1.)
            opt.step()
            losses.append([float(l1.detach()), float(l2.detach())])
        return np.mean(losses, axis=0).tolist()

    def calibrate_combined(self, L, D):
        lg = gap([L[r.rid][0] for r in self.ul])
        dg = gap([D[r.rid][0] for r in self.ul])

        def combined(rid):
            # Unclipped combined score is used only for scale and held temperature.
            return norm(L[rid][0]) / lg + DYNAMIC_WEIGHT * norm(D[rid][0]) / dg

        scale = .05 / gap([combined(r.rid) for r in self.ul])
        held_ids = sorted(self.held)
        hs = np.concatenate([combined(rid) * scale for rid in held_ids])
        hy = np.array([self.labels[rid] for rid in held_ids])

        def nll(t):
            return float(np.mean(logsumexp(hs / t, axis=1)
                                - hs[np.arange(len(hy)), hy] / t))

        opt = minimize_scalar(lambda x: nll(np.exp(x)) + .1 * (x - np.log(.05)) ** 2,
                              bounds=(np.log(.01), np.log(1.)), method='bounded')
        temp = float(max(np.exp(opt.x), .05 / np.log(4)))
        return dict(l_gap=lg, d_gap=dg, scale=scale, temperature=temp,
                    held_correct=int((hs.argmax(1) == hy).sum()),
                    held_nll=nll(temp),
                    prior='TANO bounded L + 0.25 clip(D)')

    def decision_records(self, L, D=None, cal=None, records=None, anchors=None):
        records = self.ul if records is None else records
        anchors = self.anchors if anchors is None else anchors
        if cal is None:
            cal = self.calibrate_combined(L, D) if D is not None else self.calibration_local(L)
        static = self.static if records is self.ul else self.tr.prepare_static_features(records)
        if records is not self.ul:
            static.update(mean=self.static['mean'], std=self.static['std'])
        rr = []
        for r in records:
            l, z, h = L[r.rid]
            zL = norm(l) / cal['l_gap']
            if D is not None:
                d, dh = D[r.rid]
                zD = norm(d) / cal['d_gap']
                score = (zL + DYNAMIC_WEIGHT * np.clip(zD, DYNAMIC_LOW, DYNAMIC_HIGH)) * cal['scale']
            else:
                score = zL * cal['scale']
            v = self.tr.build_relation_record(r, score, z, anchors, static['raw'][r.rid])
            v['pure_score'] = l
            if D is not None:
                v['dynamic_score'] = d
            rr.append(v)
        self.tr.update_distribution(rr, cal['temperature'], static)
        for r, v in zip(records, rr):
            l, z, h = L[r.rid]
            dl = np.clip(norm(l) / cal['l_gap'] / 10, -5, 0)
            if D is not None:
                d, dh = D[r.rid]
                dd = np.clip(norm(d) / cal['d_gap'] / 10, -5, 0)
                v['em'] = np.concatenate([unit(h), unit(dh), np.stack([dl, dd], axis=-1)], axis=-1).astype('f')
            else:
                v['em'] = np.concatenate([unit(h), dl[..., None]], axis=-1).astype('f')
        return rr, cal

    def calibration_local(self, L):
        lg = gap([L[r.rid][0] for r in self.ul])
        def combined(rid):
            return norm(L[rid][0]) / lg
        scale = .05 / gap([combined(r.rid) for r in self.ul])
        held_ids = sorted(self.held)
        hs = np.concatenate([combined(rid) * scale for rid in held_ids])
        hy = np.array([self.labels[rid] for rid in held_ids])
        def nll(t):
            return float(np.mean(logsumexp(hs / t, axis=1) - hs[np.arange(len(hy)), hy] / t))
        opt = minimize_scalar(lambda x: nll(np.exp(x)) + .1 * (x - np.log(.05)) ** 2,
                              bounds=(np.log(.01), np.log(1.)), method='bounded')
        temp = float(max(np.exp(opt.x), .05 / np.log(4)))
        return dict(l_gap=lg, scale=scale, temperature=temp,
                    held_correct=int((hs.argmax(1) == hy).sum()), held_nll=nll(temp))
