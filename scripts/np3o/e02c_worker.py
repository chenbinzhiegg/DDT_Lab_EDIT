import json
import numpy as np
import torch
from e02c_detect import Monitor

ARMS = ('normal','fault','oracle','online','latch','healthy')


def schedule(seed):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.repeat(np.arange(1,7),32))
    window = rng.permutation(np.arange(192)%3)
    start = rng.integers(np.array([8,48,88])[window],np.array([42,76,108])[window])
    stop = rng.integers(start+16,133)
    return np.stack((labels,start,stop,window),1)


class Ref:
    def __init__(self, bank, owner):
        self.bank,self.owner = bank,owner

    def __getitem__(self, index):
        return self.bank[(self.owner.mode,*index)]


class Prior(Ref):
    def __getitem__(self, step):
        return self.bank[self.owner.mode,step]


class Switch:
    def __init__(self, policy, net, bank, offsets):
        self.policy,self.offsets = policy,offsets
        observer = policy.base
        track = observer.base
        observer.ref = Ref(bank['reference05'],self)
        track.nominal = Prior(bank['nominal'],self)
        self.heading = bank['heading'].reshape(7,6)
        self.landing = bank['landing06'].reshape(7,-1)
        for name,layer in [('mlp_encoder.0',net.mlp_encoder[0]),('actor.0',net.actor[0])]:
            biases = bank[name]
            def forward(x,layer=layer,biases=biases):
                return torch.nn.functional.linear(x,layer.weight)+biases[self.mode]
            layer.forward = forward
        self.mode = None

    def act(self,x,mode,t):
        track = self.policy.base.base
        # Rebase integrated yaw to the selected policy's reference duration.
        if self.mode is not None:
            track.yaw += (self.offsets[mode,2]-self.offsets[self.mode,2])*(t-1)*.08
        self.mode = mode
        track.heading = self.heading[mode]
        self.policy.w = self.landing[mode].unbind(1)
        # Accumulate only the bias contribution of samples taken in this mode.
        for k,m in self.policy.forecast.items():
            if t<=k:
                self.policy.est[k] = self.policy.est.get(k,m['bias'])-self.offsets[mode]@m['weights'][t,:3]
        return self.policy(x)


def evaluate_jobs(env,runner,args,evaluate,cfg):
    global wrap
    root = args.trace_dir
    device = env.device
    bank,offsets,params = torch.load(root/'bank.pt',map_location=device,weights_only=True)
    sim = env.unwrapped
    mat = sim.cfg.scene.terrain.physics_material
    assert mat.static_friction==mat.dynamic_friction==1 and cfg.events.physics_material is None
    assert cfg.observations.policy.enable_corruption and args.isolate=='noise'
    terms = sim.observation_manager._group_obs_term_cfgs['policy']
    noise = [v.noise for v in terms if v.noise]
    assert len(noise)==5
    n = 192
    for term in noise:
        def paired(obs,noise,func=term.func):
            return obs+func(torch.zeros_like(obs[:n]),noise).repeat(len(ARMS),1)
        term.func = paired
    torch.backends.cuda.matmul.allow_tf32 = False
    for seed in ((23021,23022) if (root/'initial').exists() else (23031,23032)):
        args.seed = seed
        dest = root/str(seed)
        dest.mkdir()
        args.trace_dir = dest
        events = schedule(seed)
        label,on,off,_ = torch.as_tensor(events,device=device).T
        frames = []
        def instrument(policy):
            control = Switch(policy,runner.alg.actor_critic.actor_teacher_backbone,bank,offsets)
            monitor = Monitor(params,offsets)
            latch = torch.zeros_like(label)
            def run(obs):
                nonlocal latch
                t = len(frames)
                active = label*((on<=t)&(t<off))
                zero = torch.zeros_like(active)
                truth = torch.cat([zero,active,active,active,active,zero])
                x = obs.clone()
                x[:,-1,:3] += offsets[truth]
                # Persist the actual sample-time bias on each past frame.
                if t:
                    x[:,-10:-1,:3] = history[:,1:]
                history.copy_(x[:,:,:3])
                detected,residual = monitor.step(x,t)
                latch = torch.where(latch==0,detected[4*n:5*n],latch)
                mode = torch.cat([zero,zero,active,detected[3*n:4*n],latch,detected[5*n:]])
                action = control.act(x,mode,t)
                frames.append(torch.cat([truth[:,None],mode[:,None],detected[:,None],
                                         residual,x[:,-1],action],1))
                return action
            history = offsets.new_zeros(args.num_envs,10,3)
            return run
        wrap = instrument
        evaluate(env,runner,args.checkpoints[0],args)
        trace = torch.stack(frames).cpu().numpy().reshape(149,len(ARMS),n,-1)
        assert np.isfinite(trace).all()
        np.savez(dest/'switch.npz',trace=trace,events=events,arms=ARMS)
        a = np.load(dest/f'base_s{seed}_play.npz')
        print(seed,a['pass_all'].reshape(len(ARMS),n).sum(1),flush=True)
