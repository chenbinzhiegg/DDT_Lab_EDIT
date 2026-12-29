"""CPU replay of frozen checkpoints against recorded GPU policy actions."""
import json
from pathlib import Path
import sys
import types
import torch


@torch.inference_mode()
def replay(root):
    torch.set_num_threads(2)
    sys.path.insert(0,str(root/'scripts/np3o'))
    pkg = types.ModuleType('pinned_actor')
    pkg.__path__ = [str(root/'source/ddt_lab/ddt_lab/algorithms/np3o')]
    sys.modules['pinned_actor'] = pkg
    from pinned_actor.actor_critic import MlpBarlowTwinsActor
    from e06_land import Landing
    from e05_estimate import Observer
    from train_noise90 import TrackingPolicy
    from train_fixed import PhasePolicy
    errors = {}
    for c in 'ABCDEF':
        label = 'llm'+c
        s = torch.load(root/'models'/(label+'.pt'),map_location='cpu',weights_only=True)
        net = MlpBarlowTwinsActor(36,5,8,[128,64],[32,16],[512,256,128],[64],torch.nn.ELU()).eval()
        prefix = 'actor_teacher_backbone.'
        net.load_state_dict({k[len(prefix):]:v for k,v in s['model_state_dict'].items() if k.startswith(prefix)})
        net.landing_params = s.get('landing_params')
        def actor(x):
            return net(x[:,-1],x[:,-6:-1])
        idx = json.loads((root/'frozen.json').read_text())[label]['job']
        assert idx>=6
        raw = torch.load(root/f'run{idx}/motion.pt',weights_only=True).reshape(149,12,64,44)
        tr = raw[:,ord(c)-65]
        phase = PhasePolicy(actor,s['phase_table'],s['live_mix'])
        track = TrackingPolicy(phase,s['nominal'],s['noise_gains'],s.get('gyro_filter',False),
                               s.get('cushion'),s.get('history_filter',False),s.get('heading'))
        obs = Observer(track,s['reference05'],[s['estimator05']],64,s['ridge05'])
        policy = Landing(obs,s['landing06'],s['forecast08'])
        # The reset history repeats the initial observation.
        history = torch.cat([tr[:1,:,:36].expand(9,-1,-1),tr[:,:,:36]])
        pred = torch.stack([policy(history[t:t+10].transpose(0,1)) for t in range(len(tr))])
        diff = (pred-tr[:,:,36:]).abs()
        errors[c] = [diff.max().item(),diff.mean().item(),diff[10:].max().item()]
    print(json.dumps(errors,indent=2))
    if max(v[0] for v in errors.values())>1e-4:
        raise RuntimeError('check replay')
    (root/'cpu_replay.json').write_text(json.dumps(errors,indent=2))


if __name__=='__main__':
    replay(Path(sys.argv[1]).resolve())
