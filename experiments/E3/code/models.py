import torch
from torch import nn

class LSTM(nn.Module):
    def __init__(self, channels, output, length=125):
        super().__init__()
        self.rnn=nn.LSTM(channels,32,num_layers=2,batch_first=True,dropout=.1)
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,output))
    def forward(self,x):
        z,_=self.rnn(x)
        return self.head(z[:,-1])

class MixerBlock(nn.Module):
    def __init__(self,length,channels):
        super().__init__()
        self.tnorm=nn.LayerNorm((length,channels))
        self.time=nn.Sequential(nn.Linear(length,length),nn.ReLU(),nn.Dropout(.1))
        self.fnorm=nn.LayerNorm((length,channels))
        self.feature=nn.Sequential(nn.Linear(channels,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,channels),nn.Dropout(.1))
    def forward(self,x):
        x=x+self.time(self.tnorm(x).transpose(1,2)).transpose(1,2)
        return x+self.feature(self.fnorm(x))

class TSMixer(nn.Module):
    def __init__(self,channels,output,length=125):
        super().__init__()
        self.blocks=nn.Sequential(MixerBlock(length,channels),MixerBlock(length,channels))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(length*channels,output))
    def forward(self,x): return self.head(self.blocks(x))

class MovingAverage(nn.Module):
    def __init__(self,length,kernel):
        super().__init__()
        if kernel%2!=1:
            raise ValueError('Moving-average kernel must be odd')
        indices=(torch.arange(length)[:,None]+torch.arange(kernel)-kernel//2).clamp(0,length-1)
        weight=torch.zeros(length,length)
        weight.scatter_add_(1,indices,torch.full(indices.shape,1./kernel))
        self.register_buffer('weight',weight)
    def forward(self,x):
        return (x.transpose(1,2) @ self.weight.T).transpose(1,2)


class DLinear(nn.Module):
    def __init__(self,channels,output,length=25):
        super().__init__()
        self.average=MovingAverage(length,25)
        self.seasonal=nn.Linear(length*channels,output)
        self.trend=nn.Linear(length*channels,output)
    def forward(self,x):
        trend=self.average(x)
        return self.seasonal((x-trend).flatten(1))+self.trend(trend.flatten(1))


class PatchBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.attention=nn.MultiheadAttention(width,4,dropout=.1,batch_first=True)
        self.norm1=nn.LayerNorm(width)
        self.norm2=nn.LayerNorm(width)
        self.ffn=nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,width))
        self.dropout=nn.Dropout(.1)
    def forward(self,x):
        h,_=self.attention(x,x,x,need_weights=True)
        x=self.norm1(x+self.dropout(h))
        return self.norm2(x+self.dropout(self.ffn(x)))


class PatchTST(nn.Module):
    def __init__(self,channels,output,length=25):
        super().__init__()
        self.patch=5
        if length%self.patch:
            raise ValueError('Input length must be divisible by patch length')
        count=length//self.patch
        self.embedding=nn.Linear(self.patch,32)
        self.position=nn.Parameter(torch.zeros(1,count,32))
        nn.init.uniform_(self.position,-.02,.02)
        self.blocks=nn.Sequential(PatchBlock(32),PatchBlock(32))
        self.dropout=nn.Dropout(.1)
        self.head=nn.Linear(count*32,output)
        self.readout=nn.Identity() if channels==1 else nn.Linear(channels*output,output)
    def forward(self,x):
        b,l,c=x.shape
        z=x.transpose(1,2).reshape(b*c,l//self.patch,self.patch)
        z=self.blocks(self.dropout(self.embedding(z)+self.position))
        return self.readout(self.head(z.flatten(1)).reshape(b,-1))


class DenseResidual(nn.Module):
    def __init__(self,inputs,outputs,hidden=64):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(inputs,hidden),nn.ReLU(),nn.Linear(hidden,outputs),nn.Dropout(.1))
        self.skip=nn.Linear(inputs,outputs)
        self.norm=nn.LayerNorm(outputs)
    def forward(self,x):
        return self.norm(self.net(x)+self.skip(x))


class TiDE(nn.Module):
    def __init__(self,channels,output,length=25):
        super().__init__()
        inputs=length*channels
        self.output=output
        self.encoder=nn.Sequential(DenseResidual(inputs,64),DenseResidual(64,64))
        self.decoder=DenseResidual(64,output*16)
        self.temporal=nn.Sequential(DenseResidual(16,32),nn.Linear(32,1))
        self.skip=nn.Linear(inputs,output)
    def forward(self,x):
        x=x.flatten(1)
        z=self.decoder(self.encoder(x)).reshape(len(x),self.output,16)
        return self.temporal(z).squeeze(-1)+self.skip(x)


class ScaleMixing(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(inputs,outputs),nn.GELU(),nn.Linear(outputs,outputs))
    def forward(self,x):
        return self.net(x.transpose(1,2)).transpose(1,2)


class PastMixing(nn.Module):
    def __init__(self,lengths,width):
        super().__init__()
        self.average=nn.ModuleList(MovingAverage(n,5) for n in lengths)
        self.seasonal=nn.ModuleList(ScaleMixing(a,b) for a,b in zip(lengths[:-1],lengths[1:]))
        self.trend=nn.ModuleList(ScaleMixing(b,a) for a,b in zip(lengths[:-1],lengths[1:]))
        self.out=nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Linear(64,width),nn.Dropout(.1))
    def forward(self,x):
        trend=[avg(z) for avg,z in zip(self.average,x)]
        seasonal=[z-t for z,t in zip(x,trend)]
        for i,layer in enumerate(self.seasonal):
            seasonal[i+1]=seasonal[i+1]+layer(seasonal[i])
        for i in reversed(range(len(self.trend))):
            trend[i]=trend[i]+self.trend[i](trend[i+1])
        return [z+self.out(s+t) for z,s,t in zip(x,seasonal,trend)]


class TimeMixer(nn.Module):
    def __init__(self,channels,output,length=25):
        super().__init__()
        lengths=(length,length//2,length//4)
        self.embedding=nn.Linear(channels,32)
        self.blocks=nn.Sequential(PastMixing(lengths,32),PastMixing(lengths,32))
        self.predictors=nn.ModuleList(nn.Linear(n,output) for n in lengths)
        self.head=nn.Linear(32,1)
    def forward(self,x):
        scales=[x]
        for _ in range(2):
            z=scales[-1]
            scales.append(z[:,:z.shape[1]//2*2].reshape(z.shape[0],-1,2,z.shape[2]).mean(2))
        z=self.blocks([self.embedding(v) for v in scales])
        return sum(self.head(p(v.transpose(1,2)).transpose(1,2)).squeeze(-1) for p,v in zip(self.predictors,z))


def make(name,channels,output,length=125):
    return {'lstm':LSTM,'tsmixer':TSMixer,'dlinear':DLinear,'patchtst':PatchTST,
            'tide':TiDE,'timemixer':TimeMixer}[name](channels,output,length)

class RelationMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(104,64),nn.GELU(),nn.Linear(64,26))
    def forward(self,x): return self.net(x)
