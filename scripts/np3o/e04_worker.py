"""Paired B3 evaluation. Only the runtime-mirror arm transforms sensor data."""
import copy
import torch
import numpy as np
from e04_edit import build,maps


def evaluate_jobs(env,runner,args,evaluate,cfg):
    global wrap
    root = args.trace_dir
    sim = env.unwrapped
    n = args.num_envs//4
    mat = sim.cfg.scene.terrain.physics_material
    print('JOINT OBS',sim.observation_manager._group_obs_term_cfgs['policy'][3].params['asset_cfg'].joint_ids,flush=True)
    assert mat.static_friction==mat.dynamic_friction==1 and cfg.events.physics_material is None
    terms = sim.observation_manager._group_obs_term_cfgs['policy']
    noises = [term.noise for term in terms if term.noise]
    assert len(noises)==5 and n==64
    for noise in noises:
        def paired(obs,noise,func=noise.func):
            if args.seed==42:
                return obs
            return obs+func(torch.zeros_like(obs[:n]),noise).repeat(4,1)
        noise.func = paired
    torch.backends.cuda.matmul.allow_tf32 = False
    p,s,a,b = maps(env.device)
    def instrument(unused):
        def load(name):
            state = torch.load(root/(name+'.pt'),map_location=env.device,weights_only=True)
            actor = copy.deepcopy(runner.alg.actor_critic).eval()
            actor.load_state_dict(state['model_state_dict'])
            actor.actor_teacher_backbone.landing_params = state['landing_params']
            return build(actor.act_inference,state,n)
        pos,partial,mirror,negative = [load(k) for k in ('base','actor','base','minus90')]
        def run(obs):
            u,v,w,x = obs.split(n)
            return torch.cat((pos(u),partial(v),mirror(w[...,p]*s)[...,a]*b,negative(x)))
        return run
    wrap = instrument
    # Original loader checks B3's +90 metadata. Score all arms with signed -90.
    for seed in (42,24021,24022):
        args.seed = seed
        args.trace_dir = root/str(seed)
        evaluate(env,runner,root/'base.pt',args)
        data = np.load(args.trace_dir/f'base_s{seed}_play.npz')
        print(seed,data['pass_all'].reshape(4,n).sum(1),data['air_deg'].reshape(4,n).mean(1),flush=True)
