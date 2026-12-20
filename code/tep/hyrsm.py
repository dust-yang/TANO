"""HyRSM++ model and few-shot data adapter."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


MAX_LAG = 25
WINDOW = 100
STEP_MINUTES = 0.6
GRID_STEPS = np.arange(MAX_LAG + 1, dtype=np.int16)
DL_REFERENCE_ORDER = ('Mode3_ref_R04_seed73404', 'Mode5_ref_R02_seed75202', 'Mode3_ref_R02_seed73202', 'Mode2_ref_R02_seed72202', 'Mode1_ref_R03_seed71303', 'Mode4_ref_R03_seed74303', 'Mode5_ref_R01_seed75101', 'Mode4_ref_R01_seed74101', 'Mode5_ref_R03_seed75303', 'Mode4_ref_R04_seed74404', 'Mode1_ref_R01_seed71101', 'Mode2_ref_R03_seed72303', 'Mode1_ref_R02_seed71202', 'Mode3_ref_R03_seed73303', 'Mode4_ref_R02_seed74202', 'Mode2_ref_R04_seed72404', 'Mode3_ref_R01_seed73101', 'Mode5_ref_R04_seed75404', 'Mode2_ref_R01_seed72101', 'Mode1_ref_R04_seed71404')


class Data:
    def __init__(self, data_root):
        self.root = Path(data_root)
        self.observation_root = self.root / "semi-synthetic" / "DL"
        self.label_root = self.root / "labels" / "DL"
        from dataset import _files, reference_labels
        self.paths = {p.stem: p for p in _files('dl_train')}
        self.train_labels = reference_labels()
        self._cache = {}

    def load(self, record_id):
        if record_id not in self._cache:
            path = self.paths[record_id]
            with np.load(path, allow_pickle=False) as data:
                x = np.asarray(data["x"], dtype=np.float32)
                y = np.asarray(data["y"], dtype=np.float32)
            if x.ndim != 1 or x.shape != y.shape or len(x) != 125:
                raise ValueError(f"Invalid DL record: {path.name}")
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Non-finite DL record: {path.name}")
            self._cache[record_id] = (x.copy(), y.copy())
        return self._cache[record_id]

    def count(self, record_id):
        x, _ = self.load(record_id)
        return (len(x) - MAX_LAG) // WINDOW

    def window(self, record_id, index):
        x, y = self.load(record_id)
        if index != 0:
            raise IndexError(index)
        return x[:125].copy(), y[25:125].copy()

    def fit_scaler(self):
        xs, ys = [], []
        for reference in self.train_labels:
            x, y = self.window(reference["id"], 0)
            xs.append(x)
            ys.append(y)
        x, y = np.concatenate(xs), np.concatenate(ys)
        mean = np.array([x.mean(), y.mean()], dtype=np.float32)
        std = np.maximum(
            np.array([x.std(), y.std()], dtype=np.float32), 1e-5
        )
        return {"mean": mean.tolist(), "std": std.tolist()}


def candidate_pairs(x, y, steps, scaler):
    steps = np.asarray(steps, dtype=int).reshape(-1)
    if np.any((steps < 0) | (steps > MAX_LAG)):
        raise ValueError("candidate delay outside [0,25]")
    if len(x) != 125 or len(y) != 100:
        raise ValueError("Window must be input125/output100")
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    xx = (x - mean[0]) / std[0]
    yy = (y - mean[1]) / std[1]
    indices = 25 + np.arange(100)[None, :] - steps[:, None]
    shifted = xx[indices].astype(np.float32)
    repeated_y = np.broadcast_to(yy, (len(steps), 100)).astype(np.float32)
    return torch.from_numpy(
        np.stack(
            [shifted, repeated_y, shifted * repeated_y, shifted - repeated_y],
            axis=1,
        ).copy()
    )


def bank(data, scaler):
    return torch.stack(
        [
            candidate_pairs(
                *data.window(reference["id"], 0),
                [reference["tau_steps"]],
                scaler,
            )[0]
            for reference in data.train_labels
        ]
    )


class ResidualTemporal(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.dw = nn.Conv1d(width,width,5,padding=2*dilation,dilation=dilation,groups=width)
        self.pw = nn.Conv1d(width,width,1)
        self.norm = nn.GroupNorm(4,width)
    def forward(self,x):
        return x+0.5*F.gelu(self.norm(self.pw(self.dw(x))))

class RelationEncoder(nn.Module):
    """Action-conditioned relation encoder; takes (candidate aligned x, current y).
    The zero-lag *unshifted* observation is NOT passed to this encoder as if aligned.
    """
    def __init__(self,dim=24,tokens=25):
        super().__init__()
        if dim%4:raise ValueError('dim must be multiple of four')
        self.dim,self.tokens=dim,tokens
        self.stem=nn.Sequential(nn.Conv1d(4,dim,7,padding=3),nn.GELU(),
                                ResidualTemporal(dim,1),ResidualTemporal(dim,2),
                                ResidualTemporal(dim,4))
        self.intra=nn.MultiheadAttention(dim,4,batch_first=True)
        self.norm=nn.LayerNorm(dim)
        self.position=nn.Parameter(torch.zeros(1,tokens,dim))
        nn.init.normal_(self.position,std=0.02)
    def forward(self, pairs):
        if pairs.ndim != 3 or pairs.shape[1:] != (4, 100):
            raise ValueError("Expected [N,4,100] candidate relations")
        z = self.stem(pairs)
        if z.size(-1) % self.tokens:
            raise ValueError("Equal-size pooling bins required")
        z = z.reshape(z.size(0), z.size(1), self.tokens,
                      z.size(-1) // self.tokens).mean(-1).transpose(1, 2)
        z = z + self.position
        idx = torch.arange(z.shape[1], device=z.device)
        mask = (idx[:, None] - idx[None, :]).abs() > 2
        a, _ = self.intra(z, z, z, attn_mask=mask, need_weights=False)
        return self.norm(z + a)


class CoreMatcher(nn.Module):
    def __init__(self, dim=24, tokens=25):
        super().__init__()
        self.dim, self.tokens = dim, tokens
        self.encoder=RelationEncoder(dim=dim,tokens=tokens)
        self.support_inter=nn.MultiheadAttention(dim,4,batch_first=True)
        self.query_inter=nn.MultiheadAttention(dim,4,batch_first=True)
        self.snorm=nn.LayerNorm(dim);self.qnorm=nn.LayerNorm(dim)
        self.log_scale=nn.Parameter(torch.tensor(1.))

    def contextualize(self,q,s):
        if s.ndim!=3 or s.size(0)<1:raise ValueError('Need reference support')
        summary=s.mean(dim=1)[None,:,:]
        ctx,_=self.support_inter(summary,summary,summary,need_weights=False)
        ss=self.snorm(s+0.25*ctx.squeeze(0)[:,None,:])
        bank=ss.mean(dim=1)[None,:,:].expand(q.size(0),-1,-1)
        x,_=self.query_inter(q,bank,bank,need_weights=False)
        qq=self.qnorm(q+0.25*x)
        return qq,ss

    def score_encoded(self,q,s):
        qq,ss=self.contextualize(q,s)
        qn=F.normalize(qq,dim=-1);sn=F.normalize(ss,dim=-1)
        dot=torch.einsum('qtd,sud->qstu',qn,sn)
        per_ref=.5*(dot.amax(-1).mean(-1)+dot.amax(-2).mean(-1))
        scaled=F.softplus(self.log_scale)*8.0
        return (torch.logsumexp(scaled*per_ref,dim=1)-per_ref.new_tensor(s.size(0)).log())/8.0

    @staticmethod
    def coherence_loss(q,s):
        def local_loss(x):
            z=F.normalize(x,dim=-1)
            return (z[:,1:]-z[:,:-1]).square().sum(-1).mean()
        return .5*(local_loss(q)+local_loss(s))

    def forward(self,query_pairs,support_pairs,return_reg=False):
        q=self.encoder(query_pairs); s=self.encoder(support_pairs)
        score=self.score_encoded(q,s)
        if return_reg:
            return score,self.coherence_loss(q,s)
        return score



def build_model(seed):
    torch.manual_seed(seed)
    return CoreMatcher(dim=24, tokens=25)
