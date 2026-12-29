"""Sagittal reflection of D1H B3 inference parameters, no gradient updates."""
import torch

def maps(device='cpu'):
    p = torch.arange(36,device=device)
    s = torch.ones(36,device=device)
    s[[0,2,4,7,8]] = -1
    a = torch.tensor([4,5,6,7,0,1,2,3],device=device)
    b = torch.tensor([-1.,1,1,1,-1,1,1,1],device=device)
    for i in (9,17):
        p[i:i+8] = i+a
        s[i:i+8] = b
    p[25:33],s[25:33] = a+25,b
    return p,s,a,b


def edit(state, full=True):
    p,s,a,b = maps()
    m = state['model_state_dict']
    prefix = 'actor_teacher_backbone.'
    for name in ('_mean','_std','_var'):
        k = prefix+'obs_normalizer.'+name
        m[k] = m[k][...,p]*(s if name=='_mean' else 1)
    w = m[prefix+'mlp_encoder.0.weight'].view(128,5,36)
    w.copy_(w[...,p]*s)
    w = m[prefix+'actor.0.weight']
    w[:,-36:] = w[:,19+p]*s
    for suffix in ('weight','bias'):
        k = prefix+'actor.6.'+suffix
        m[k] = m[k][a]*(b[:,None] if suffix=='weight' else b)
    if not full:
        return
    state['target'] = -90
    state['phase_table'] = state['phase_table'][...,a]*b
    x = state['landing_params']
    x[...,3:] = x[...,3+a]*b
    for k in ('reference05','nominal'):
        state[k] = state[k][...,p]*s
    # The ridge input contains ten frames of the 23 predicted features plus actions.
    idx = [*range(6),*range(9,25),35,*range(25,33)]
    perm = [idx.index(int(p[i])) for i in idx]
    sign = s[idx]
    w = state['ridge05'].view(149,10,31,23)
    w.copy_(w[:,:,perm,:][...,perm[:23]]*sign[:,None]*sign[:23])
    for model in state['forecast08'].values():
        model['weights'] = model['weights'][...,p]*s
    state['cushion'][[1,3,4,5,6,7]] *= -1
    state['heading'][[2,5]] *= -1
    state['landing06'][[12,14,17,21,22,25,26,27,28,29,30,35,36,37,38,39,40,41,42]] *= -1


def build(base,state,n):
    from train_fixed import PhasePolicy
    from train_noise90 import TrackingPolicy
    from e05_estimate import Observer
    from e06_land import Landing
    phase = PhasePolicy(base,state['phase_table'],state['live_mix'])
    track = TrackingPolicy(phase,state['nominal'],state['noise_gains'],state.get('gyro_filter',False),
                           state['cushion'],state.get('history_filter',False),state['heading'])
    track.target_sign = state['target']/90
    observer = Observer(track,state['reference05'],[state['estimator05']],n,state['ridge05'])
    return Landing(observer,state['landing06'],state['forecast08'])
