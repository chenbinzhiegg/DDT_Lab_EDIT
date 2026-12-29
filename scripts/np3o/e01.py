"""Prepare pinned EGG evaluator, immutable candidates and isolated Isaac runs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
EGG = ROOT.parent / 'DDT_Lab_EGG'
MODES = ('base', 'oracle', 'fault', 'history', 'current', 'both')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out):
    protocol = json.loads((ROOT/'docs/spin90/benchmark/protocol.json').read_text())
    model = protocol['models']['B3']
    src = EGG/model['path']
    if digest(src) != model['sha256']:
        raise ValueError('B3 hash mismatch')
    archive = subprocess.check_output(['git','archive',protocol['revision'],'source','scripts'],cwd=EGG)
    subprocess.run(['tar','xf','-'],input=archive,cwd=out,check=True)
    shutil.copytree(EGG/'ddt_ros2_control', out/'ddt_ros2_control')
    folder = out/'scripts/np3o'
    shutil.copy(Path(__file__).with_name('instrument.py'), folder)
    path = folder/'eval_spin30.py'
    code = path.read_text()
    builder = code[code.index('        from train_fixed import PhasePolicy'):code.index('    if args.course:',code.index('def evaluate('))]
    line = '    robot = sim.scene[\'robot\']'
    i = code.index(line, code.index('def evaluate('))
    code = code[:i] + '''    from instrument import Recorder
    def rebuild(ckpt):
        policy = load_policy(runner, ckpt)
''' + builder + '''        return policy
    recorder = Recorder(runner, args.trace_dir, rebuild)
    policy = recorder.wrap(policy, ckpt.stem)
''' + code[i:]
    code = code.replace('    trace = torch.stack(records, 0)', '    recorder.finish(ckpt)\n    trace = torch.stack(records, 0)')
    path.write_text(code)
    shutil.copyfile(src,out/'original.pt')
    for mode in MODES:
        s = torch.load(src, map_location='cpu', weights_only=True)
        m = s['model_state_dict']
        p = 'actor_teacher_backbone.'
        d = torch.zeros(36)
        d[2] = 0.1 / (m[p+'obs_normalizer._std'][0,2]+0.01)
        for key, which in [('mlp_encoder.0','history'),('actor.0','current')]:
            if mode in (which,'both'):
                w = m[p+key+'.weight']
                delta = d.repeat(5) if which == 'history' else torch.cat((torch.zeros(19),d))
                m[p+key+'.bias'] -= w @ delta
        torch.save(s,out/f'{mode}.pt')
    (out/'hashes.json').write_text(json.dumps({f.name:digest(f) for f in out.glob('*.pt')},indent=2))


def simulate(out, modes, groups, oracle=False):
    env = dict(os.environ, PYTHONPATH=str(out/'source/ddt_lab')+os.pathsep+os.getenv('PYTHONPATH',''),
               NVIDIA_TF32_OVERRIDE='0')
    for name, n, seed in groups:
        dest = out/name
        dest.mkdir()
        cmd = [sys.executable,'-u','scripts/np3o/eval_spin30.py','--headless','--target','90',
               '--num_envs',str(n),'--seed',str(seed),'--trace_dir',str(dest),'--save_full',
               '--output',str(dest/'result.json')]
        if name == 'noise' or name.startswith('hold'):
            cmd += ['--isolate','noise']
        cmd += [str(out/f'{m}.pt') for m in modes]
        (dest/'command.json').write_text(json.dumps(cmd))
        with (dest/'sim.log').open('w') as log:
            subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        payload = json.loads((dest/'result.json').read_text())
        if (payload['seed'], payload['num_envs'], payload['corruption']) != (seed, n, name != 'clean'):
            raise ValueError(f'Protocol mismatch: {dest}')
        res = payload['results']
        counts = {k:v['summary']['pass_all'] for k,v in res.items()}
        print(name,counts,flush=True)
        if not oracle:
            continue
        a,b = counts['base.pt'], counts['oracle.pt']
        if (name=='clean' and min(a,b)!=16) or abs(a-b)>3:
            raise RuntimeError('oracle gate failed')


if __name__ == '__main__':
    out = ROOT/'runs'/sys.argv[1]
    out.mkdir(parents=True)
    prepare(out)
    simulate(out, MODES, [('clean',16,42),('noise',64,21001)], oracle=True)
