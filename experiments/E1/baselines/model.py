"""Generic causal residual TCN; independent implementation of Bai et al. (2018)."""
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

class CausalConv(nn.Module):
    def __init__(self, cin, cout, dilation):
        super().__init__()
        self.pad = 2*dilation
        self.conv = weight_norm(nn.Conv1d(cin, cout, 3, dilation=dilation))
    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))

class Block(nn.Module):
    def __init__(self, cin, cout, d, dropout):
        super().__init__()
        self.net = nn.Sequential(CausalConv(cin,cout,d), nn.ReLU(), nn.Dropout(dropout), CausalConv(cout,cout,d), nn.ReLU(), nn.Dropout(dropout))
        self.skip = nn.Conv1d(cin,cout,1) if cin!=cout else nn.Identity()
    def forward(self,x):
        return F.relu(self.net(x)+self.skip(x))

class TCNRegressor(nn.Module):
    def __init__(self,width=16,dropout=.1):
        super().__init__()
        self.encoder=nn.Sequential(*(Block(3 if i==0 else width,width,2**i,dropout) for i in range(5)))
        self.head=nn.Linear(width,1)
    def forward(self,x):
        h=self.encoder(x); mask=x[:,2:3]
        return self.head((h*mask).sum(-1)/mask.sum(-1).clamp_min(1)).squeeze(-1)
