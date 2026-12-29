"""Causal gyro innovation monitor. No simulator dependencies."""
import json
import torch


def features(x):
    return torch.cat([x[...,3:6],x[...,9:33]],-1)


def fit(root):
    torch.set_num_threads(4)
    key = json.loads((root/'key.json').read_text())
    xs, ys = [], []
    for i in range(14):
        job = json.loads((root/f'job{i}.json').read_text())
        assert job['seed'] in (22000,22001)
        n = len(job['rows'])*64
        tr = torch.load(root/f'run{i}/motion.pt',weights_only=True)[:,:n,:36]
        y = tr[:,:,:3].clone()
        for b,r in enumerate(job['rows']):
            if r['case']!='normal':
                j,v = key[r['case']]
                y[:,64*b:64*b+64,j] -= v
        keep = (y.abs().amax((0,2)) < 2.5) & (tr[:,:,5].amax(0) < -.75)
        xs.append(features(tr[:,keep]))
        ys.append(y[:,keep])
    import numpy as np
    for seed in (23021,23022):
        a = torch.from_numpy(np.load(root.parent/'e02c01'/str(seed)/'switch.npz')['trace'][:,0,:,6:42])
        xs.append(features(a).repeat(1,4,1))
        ys.append(a[:,:,:3].repeat(1,4,1))
    x,y = torch.cat(xs,1),torch.cat(ys,1)
    result = []
    for t in range(149):
        u = x[torch.arange(t-2,t+1).clamp_min(0)].transpose(0,1).flatten(1)
        mu,std = u.mean(0),u.std(0).clamp_min(.015)
        z = (u-mu)/std
        w = torch.linalg.solve(z.T@z+400*torch.eye(z.shape[1]),z.T@(y[t]-y[t].mean(0)))
        residual = y[t]-y[t].mean(0)-z@w
        result.append((mu,std,w,y[t].mean(0),residual.std(0).clamp_min(.035)))
    return tuple(torch.stack(a) for a in zip(*result))


class Monitor:
    def __init__(self, params, offsets):
        self.params,self.offsets = params,offsets
        self.logp = None

    def step(self, x,t):
        mu,std,w,b,sigma = (v[t] for v in self.params)
        residual = x[:,-1,:3]-((features(x[:,-3:]).flatten(1)-mu)/std@w+b)
        if t == 0:
            self.history = []
            self.mode = torch.zeros(len(x),device=x.device,dtype=torch.long)
            self.since = torch.full_like(self.mode,-10)
        self.history.append(residual.clamp(-.18,.18))
        recent = torch.stack(self.history[-8:])
        evidence = recent.mean(0) @ self.offsets.T * 10
        peak,index = evidence.max(1)
        hold = (recent[-5:].mean(0)*self.offsets[self.mode]).sum(1)*10
        leave = (self.mode!=0)&(hold<.041)&(t-self.since>=4)
        enter = (self.mode==0)&(peak>.077)&(t-self.since>=7)&(t>=7)
        self.since = torch.where(enter|leave,t,self.since)
        self.mode = torch.where(leave,0,torch.where(enter,index,self.mode))
        return self.mode,residual
