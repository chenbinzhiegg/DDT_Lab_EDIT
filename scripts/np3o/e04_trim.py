"""Single vectorized pre-takeoff steering ablation, no learning."""
import json
import torch
import numpy as np

def evaluate_jobs(env,runner,args,evaluate,cfg):
    global wrap
    root = args.trace_dir
    choices = [(0,1,0.)]+[(lo,hi,d) for lo,hi,step in [(24,49,.012),(45,62,.025),(51,63,.05)]
                            for d in [step*i for i in (-4,-2,-1,1,2,4)]]
    n = 32
    assert n*len(choices)==args.num_envs
    state = torch.load(root/'minus90.pt',map_location=env.device,weights_only=True)
    tables = state['phase_table'].repeat(len(choices),1,1)
    for i,(lo,hi,d) in enumerate(choices):
        tables[i,lo:hi,3] -= d
        tables[i,lo:hi,7] += d
    sim = env.unwrapped
    assert cfg.events.physics_material is None and cfg.observations.policy.enable_corruption
    terms = sim.observation_manager._group_obs_term_cfgs['policy']
    def instrument(policy):
        policy.base.base.target_sign = -1
        if not frozen:
            phase = policy.base.base.policy
            phase.table = tables.repeat_interleave(n,0)
            phase.mix = phase.mix.expand(args.num_envs,-1,-1)
        return policy
    wrap = instrument
    for term in terms:
        if term.noise:
            def paired(obs,noise,func=term.noise.func):
                if args.seed==42:
                    return obs
                if frozen:
                    return func(obs,noise)
                return obs+func(torch.zeros_like(obs[:n]),noise).repeat(len(choices),1)
            term.noise.func = paired
    torch.backends.cuda.matmul.allow_tf32 = False
    def run(seed,name):
        args.seed = seed
        args.trace_dir = root/name
        stem = 'trimmed' if frozen else 'minus90'
        evaluate(env,runner,root/(stem+'.pt'),args)
        a = np.load(args.trace_dir/f'{stem}_s{seed}_play.npz')
        bad = ~np.logical_and.reduce([a['cond_no_'+k] for k in (
            'exceedance','fall','self_contact','nonwheel_contact','premature_reset')])
        results = []
        for i in range(1 if frozen else len(choices)):
            sl = slice(0,64) if frozen else slice(i*n,(i+1)*n)
            results.append([int(a['pass_all'][sl].sum()),int(bad[sl].sum()),
                           *[round(float(a[k][sl].mean()),4) for k in ('pre_max_abs_deg','air_deg','final_heading_deg','post_offset_max_deg')]])
        print(name,results,flush=True)
        return results
    frozen = False
    clean,dev = run(42,'clean'),run(24030,'dev')
    best = min(range(len(choices)),key=lambda i:(clean[i][0]!=n,dev[i][1],-dev[i][0],abs(dev[i][2]-8.4)))
    state['phase_table'] = tables[best:best+1].clone()
    torch.save(state,root/'trimmed.pt')
    frozen = True
    result = dict(choices=choices,clean=clean,dev=dev,best=best)
    for seed in (42,24031,24032):
        result[str(seed)] = run(seed,str(seed))[0]
    (root/'trim.json').write_text(json.dumps(result,indent=2))
