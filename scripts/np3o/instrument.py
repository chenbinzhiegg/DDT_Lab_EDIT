"""Record policy branches without changing the physics evaluator."""
from collections import defaultdict
import json
import torch


def inject(obs, mode):
    if mode in ('base','original'):
        return obs
    x = obs.clone()
    v = x[:,:,2].double() + 0.1
    x[:,:,2] = v - 0.1 if mode == 'oracle' else v
    return x


class Recorder:
    def __init__(self, runner, dest, rebuild):
        self.net = runner.alg.actor_critic.actor_teacher_backbone
        self.dest, self.rebuild = dest, rebuild
        torch.backends.cuda.matmul.allow_tf32 = False

    def wrap(self, policy, mode, scope='full'):
        self.frames = defaultdict(list)
        self.handles = []
        def save(key, value):
            self.frames[key].append(value.clone())
        def hook(key):
            return lambda module, args, output: save(key, output)
        for key, layer in [('history',self.net.mlp_encoder[0]),('current',self.net.actor[0]),
                           ('actor',self.net.actor),('raw_landing',self.net)]:
            self.handles.append(layer.register_forward_hook(hook(key)))
        def tap(fn, key):
            def call(x):
                if key == 'network' and scope == 'network':
                    x = inject(x,mode)
                save(key+'_input',x)
                y = fn(x)
                save(key,y)
                return y
            return call
        observer = policy.base
        tracking = observer.base
        phase = tracking.policy
        phase.base = tap(phase.base,'network')
        tracking.policy = tap(phase,'phase')
        # Observer and Landing access attributes on their children.
        def run(obs):
            if obs.shape[1:] != (10,36):
                raise ValueError(obs.shape)
            save('obs',obs)
            x = inject(obs,mode) if scope == 'full' else obs
            save('input',x)
            y = policy(x)
            save('correction',observer.corrections[-1])
            save('action',y)
            return y
        return run

    def collect(self):
        for h in self.handles:
            h.remove()
        data = {k:torch.stack(v) for k,v in self.frames.items()}
        for k,v in data.items():
            if not v.isfinite().all():
                raise ValueError(k)
        return data

    def finish(self, ckpt):
        data = self.collect()
        torch.save({k:v.cpu() for k,v in data.items()},self.dest/(ckpt.stem+'_control.pt'))
        if (ckpt.parent/'edits.json').exists():
            return
        if ckpt.stem != 'base' or self.dest.name != 'clean':
            return
        report = {}
        for scope in ('network','full'):
            for mode in ('original','fault','history','current','both','oracle'):
                run = self.wrap(self.rebuild(ckpt.with_name(mode+'.pt')),mode,scope)
                for x in data['obs']:
                    run(x)
                result = self.collect()
                row = {}
                for key,v in result.items():
                    err = (v-data[key]).abs().flatten(1).amax(1)
                    idx = (err>1e-5).nonzero()
                    row[key] = [err.max().item(),int(idx[0,0]) if len(idx) else None]
                report[scope+'/'+mode] = row
                (self.dest/'replay.json').write_text(json.dumps(report,indent=2))
                print(scope,mode,row['action'],row['history'],row['current'],flush=True)
                if mode in ('original','oracle') and row['action'][0]>1e-5:
                    raise RuntimeError('replay gate')
                if mode=='both' and scope=='network' and max(row[k][0] for k in ('history','current'))>1e-5:
                    raise RuntimeError('affine gate')
