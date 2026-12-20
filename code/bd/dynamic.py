"""Candidate-conditioned dynamic branch."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from local_model import CandidateSLSTM, R
from dataset import N_CANDIDATES

class DynamicModel(nn.Module):
    """Shared temporal features and independent relation readouts."""

    def __init__(self):
        super().__init__()
        self.encoder = CandidateSLSTM(20, with_prediction=True, input_channels=2, embedding_start=R)
        initial_head = self.encoder.head
        self.encoder.head = None
        self.extra = nn.Conv1d(20, 4, 1)
        self.prediction = nn.Conv1d(24, 1, 1)
        with torch.no_grad():
            self.prediction.weight.zero_()
            self.prediction.weight[:, :20].copy_(initial_head.weight)
            self.prediction.bias.copy_(initial_head.bias)
        self.relation = nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 24))
        self.relation_score = nn.Sequential(nn.Linear(24, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.relation_score[-1].weight)
        nn.init.zeros_(self.relation_score[-1].bias)

    def latent(self, x):
        h = self.encoder(x, return_sequence=True)
        return torch.cat((h, self.extra(h)), 1)

    def components(self, x, target):
        h = self.latent(x)
        pooled = h[:, :, R:].mean(-1)
        z = self.relation(pooled)
        pure = self.relation_score(z).squeeze(-1)
        e = (self.prediction(h).squeeze(1)[:, R:] - target).square().mean(-1)
        dyn = -2 * torch.log(e + 5e-5)
        combined = dyn + .25 * torch.tanh(pure)
        return combined, z, pure, dyn, e, pooled


def optimize(model, opt, legal, cache, steps, seed, unknown):
    rng = np.random.default_rng(seed)
    queues = [[], []]
    model.train()
    logs = []
    for step in range(steps):
        u = int(step % 4 == 3)
        pool = unknown if u else legal
        if not queues[u]:
            queues[u].extend(rng.permutation(len(pool)).tolist())
        rid, k, target = pool[queues[u].pop()]
        delays = list(range(N_CANDIDATES)) if target < 0 else sorted({target} | {target+i for i in (-2,-1,1,2) if 0 <= target+i < N_CANDIDATES})
        x, y = cache[rid]
        score, z, pure, dyn, e, _ = model.components(x[k, delays], y[k])
        ce = e.new_zeros(())
        if target >= 0:
            j = delays.index(target)
            dloss = e[j]
            ce = F.cross_entropy(score[None], torch.tensor([j], device=e.device))
            loss = dloss + .01*ce
        else:
            dloss = (dyn.detach().softmax(0)*e).sum()
            loss = dloss
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite encoder loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        logs.append([float(v.detach()) for v in (dloss, ce, loss)])
    return dict(zip(('dynamic_loss', 'ce', 'weighted_loss'), np.mean(logs, axis=0).tolist()))


