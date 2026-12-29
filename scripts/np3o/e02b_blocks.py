"""Batch-specific checkpoint parameters. No access to evaluator labels or inputs."""
import torch


def change(s, r):
    if 'multi' not in r:
        return 0.
    j,o,t,f,b,z,l,q = r['multi']
    s['reference05'][:,-1,j] += o
    s['nominal'][:,:,j] += t
    s['heading'][2] += b
    s['heading'][5] += z
    s['landing06'][22] += l
    s['landing06'][30] += q
    norm = 149*o**2+1500*t**2+b*b+z*z+l*l+q*q
    for m in s['forecast08'].values():
        delta = f*m['weights'][:,j].sum().item()
        m['bias'] += delta
        norm += delta**2
    return norm


class Reference:
    def __init__(self, ref, batch):
        self.ref, self.batch = ref,batch

    def __getitem__(self, idx):
        return self.ref[(slice(None),*idx)].repeat_interleave(self.batch,0)


class Prior:
    def __init__(self, nominal, batch):
        self.nominal = nominal
        self.groups = torch.arange(len(nominal),device=nominal.device).repeat_interleave(batch)

    def __getitem__(self, step):
        return self.nominal[self.groups,step]


def configure(policy, rows, batch, norms):
    observer = policy.base
    tracking = observer.base
    blocks = []
    for i,r in enumerate(rows):
        s = dict(reference05=observer.ref.clone(),nominal=tracking.nominal.clone(),
                 heading=tracking.heading.flatten().clone(),landing06=torch.cat(policy.w),
                 forecast08={k:dict(m) for k,m in policy.forecast.items()})
        norms[i] += change(s,r)
        blocks.append(s)
    def stack(k):
        return torch.stack([s[k] for s in blocks])
    observer.ref = Reference(stack('reference05'),batch)
    tracking.nominal = Prior(stack('nominal'),batch)
    tracking.heading = stack('heading').repeat_interleave(batch,0)
    policy.w = stack('landing06').repeat_interleave(batch,0).unbind(1)
    for k,m in policy.forecast.items():
        m['bias'] = norms.new_tensor([s['forecast08'][k]['bias'] for s in blocks]).repeat_interleave(batch)
    assert norms.isfinite().all()
