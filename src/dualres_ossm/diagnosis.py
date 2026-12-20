"""Published diagnosis adapters used in the revision experiments."""
import torch
from torch import nn
from torch.nn import functional as F
from .model import seed_all

def tfn(classes, seed):
    from .upstream import author
    module = author('TFN', 'Models.TFN')
    seed_all(seed)
    return module.TFN_STTF(in_channels=1, out_channels=classes, mid_channel=64)

class MSCConv(nn.Module):
    """Xin et al. eqs4–7: split, pool4/conv/resize/tanh, product, concat."""
    def __init__(self,channels=64):
        super().__init__();h=channels//2
        self.k1=nn.Conv2d(h,h,3,padding=1,bias=False)
        self.k2=nn.Conv2d(h,h,3,padding=1,bias=False)
        self.k3=nn.Conv2d(h,h,3,padding=1,bias=False)
    def forward(self,x):
        a,b=x.chunk(2,dim=1)
        pooled=F.avg_pool2d(a,4,4)
        context=F.interpolate(self.k2(pooled),size=a.shape[-2:],mode='bilinear',align_corners=False)
        return torch.cat((torch.tanh(a+context)*self.k3(a),self.k1(b)),1)

def bnrelu(n):return nn.Sequential(nn.BatchNorm2d(n),nn.ReLU())

class MSCResNet(nn.Module):
    """Table I: 64-channel stem, two-MSC basic block, 64→256 bottleneck."""
    def __init__(self,classes,n_fft=256,hop=64):
        super().__init__();self.n_fft=n_fft;self.hop=hop
        self.register_buffer('window',torch.hann_window(n_fft,periodic=True))
        self.stem=nn.Sequential(nn.Conv2d(1,64,7,stride=2,padding=3,bias=False),bnrelu(64),nn.MaxPool2d(3,2,1))
        self.block1=nn.Sequential(MSCConv(),bnrelu(64),MSCConv(),nn.BatchNorm2d(64))
        self.block2=nn.Sequential(nn.Conv2d(64,64,1,bias=False),bnrelu(64),MSCConv(),bnrelu(64),nn.Conv2d(64,256,1,bias=False),nn.BatchNorm2d(256))
        self.skip2=nn.Sequential(nn.Conv2d(64,256,1,bias=False),nn.BatchNorm2d(256))
        self.fc=nn.Linear(256,classes)
    def spectrum(self,x):
        z=torch.stft(x,self.n_fft,self.hop,window=self.window,center=False,return_complex=True)
        return z.abs().clamp_min(1e-8).log().unsqueeze(1)
    def forward_image(self,z):
        z=self.stem(z);z=F.relu(z+self.block1(z));z=F.relu(self.skip2(z)+self.block2(z))
        return self.fc(F.adaptive_avg_pool2d(z,1).flatten(1))
    def forward(self,x):return self.forward_image(self.spectrum(x))

class Classifier(nn.Module):
    def __init__(self,method,classes,device,seed=41):
        super().__init__();self.method=method;seed_all(seed)
        self.net=tfn(classes,seed) if method=='tfn_sttf' else MSCResNet(classes) if method=='mscresnet' else None
        assert self.net is not None,method
        self.to(device)
    def forward(self,x):return self.net(x[:,None]) if self.method=='tfn_sttf' else self.net(x)
    def loss(self,z,y):return F.cross_entropy(z,y)
    def scores(self,z):return z.softmax(-1)
