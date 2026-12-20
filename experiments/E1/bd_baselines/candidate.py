import torch
from torch import nn
from torch.nn import functional as F
from model import TCNRegressor
from data import ds


class CandidateTCN(TCNRegressor):
    def features(self, x):
        xs=x[:,0].unfold(-1,ds.WINDOW,1).flip(1)
        ys=x[:,1,ds.MAX_LAG:].unsqueeze(1).expand_as(xs)
        z=torch.stack((xs,ys,torch.ones_like(xs)),2).reshape(len(x)*ds.N_CANDIDATES,3,ds.WINDOW)
        return self.encoder(z).mean(-1).reshape(len(x),ds.N_CANDIDATES,16)

    def forward(self,x):
        return self.head(self.features(x)).squeeze(-1)


class CandidateRegression(CandidateTCN):
    def __init__(self, center, scale, dropout=.1, ranking=False):
        super().__init__(16,dropout)
        self.center=center; self.scale=scale
        self.register_buffer('grid',(torch.arange(ds.N_CANDIDATES,dtype=torch.float32)-center)/scale)
        if ranking:
            self.arc=nn.Linear(ds.N_CANDIDATES*16,2)
            nn.init.trunc_normal_(self.arc.weight,std=.02)
            nn.init.zeros_(self.arc.bias)

    def read(self,h,params=None):
        scores=self.head(h) if params is None else F.linear(h,*params)
        return (scores.squeeze(-1).softmax(-1)*self.grid).sum(-1)

    def forward(self,x):
        return self.read(self.features(x))
