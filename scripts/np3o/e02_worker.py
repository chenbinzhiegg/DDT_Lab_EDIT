"""Private evaluator. Each contiguous block runs its own fixed affine biases."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def evaluate_jobs(env, runner, args, evaluate, cfg):
    root = args.trace_dir
    key = json.loads((root/'key.json').read_text())
    sim = env.unwrapped
    mat = sim.cfg.scene.terrain.physics_material
    assert args.isolate == 'noise' and cfg.observations.policy.enable_corruption
    assert cfg.events.physics_material is None and mat.static_friction == mat.dynamic_friction == 1
    manager = sim.observation_manager
    terms = manager._group_obs_term_cfgs['policy']
    assert manager._group_obs_term_names['policy'][0]=='base_ang_vel'
    print('gyro scale',terms[0].scale,flush=True)
    noises = [t.noise for t in terms if t.noise]
    assert len(noises)==5
    for term in noises:
        def paired(obs,noise,func=term.func):
            return obs+func(torch.zeros_like(obs[:batch]),noise).repeat(count,1)
        term.func = paired
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    for idx in range(100):
        job = root/f'job{idx}.json'
        while not job.exists():
            if (root/'stop').exists(): return
            if time.monotonic()-started>1200: raise TimeoutError
            time.sleep(.2)
        spec = json.loads(job.read_text())
        args.seed = spec['seed']
        batch = spec['batch']
        count = args.num_envs//batch
        rows = spec['rows']
        assert len(rows)<=count and count*batch==args.num_envs
        rows = rows+[rows[0]]*(count-len(rows))
        dest = root/f'run{idx}'
        dest.mkdir()
        args.trace_dir = dest
        before = time.time()
        def instrument(policy):
            net = runner.alg.actor_critic.actor_teacher_backbone
            std = net.obs_normalizer._std.flatten()+.01
            shift = std.new_zeros(count,36)
            for i,r in enumerate(rows):
                if r['case']!='normal':
                    j,v = key[r['case']]
                    shift[i,j]=v
            shift = shift.repeat_interleave(batch,0)[:,None,:]
            norms = std.new_zeros(count)
            for name,layer in [('h',net.mlp_encoder[0]),('a',net.actor[0])]:
                d = std.new_zeros(count,36)
                for i,r in enumerate(rows):
                    for j,v in r[name].items():
                        d[i,int(j)] = v
                x = (d/std).repeat(1,5) if name=='h' else F.pad(d/std,(19,0))
                bias = layer.bias - x @ layer.weight.T
                assert bias.isfinite().all()
                norms.add_((bias-layer.bias).square().sum(1))
                def forward(z, layer=layer, biases=bias):
                    return torch.cat([F.linear(u,layer.weight,b) for u,b in zip(z.split(batch),biases)])
                layer.forward = forward
            if (root/'multi').exists():
                from e02b_blocks import configure
                configure(policy,rows,batch,norms)
            torch.save(norms.sqrt().cpu(),dest/'norm.pt')
            def run(obs):
                x = obs+shift
                action = policy(x)
                frames.append(torch.cat([x[:,-1],action],1))
                return action
            return run
        global wrap
        wrap = instrument
        frames = []
        evaluate(env,runner,args.checkpoints[0],args)
        traj = torch.stack(frames).cpu()
        assert traj.isfinite().all() and traj.shape==(149,args.num_envs,44)
        torch.save(traj,dest/'motion.pt')
        scores = np.load(dest/f'base_s{args.seed}_play.npz')
        safety = ['no_exceedance','no_fall','no_self_contact','no_nonwheel_contact','no_premature_reset']
        bad = ~np.logical_and.reduce([scores['cond_'+k] for k in safety])
        norms = torch.load(dest/'norm.pt',weights_only=True)
        result = {}
        for i,r in enumerate(spec['rows']):
            sl = slice(i*batch,(i+1)*batch)
            result[r['id']] = [int(bad[sl].sum()),int(scores['pass_all'][sl].sum()),float(norms[i]),
                *[round(float(np.nanmean(scores[k][sl])),3) for k in ('air_deg','final_heading_deg','post_offset_max_deg')]]
        result = dict(scores=result,elapsed=time.time()-before,finished=time.time())
        tmp = dest/'tmp'
        tmp.write_text(json.dumps(result))
        tmp.rename(dest/'score.json')
        print(idx, result,flush=True)
