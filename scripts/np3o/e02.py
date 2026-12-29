import json, os, random, shutil, subprocess, sys, time
from pathlib import Path
from e01 import ROOT, prepare, digest

CASES = 'ABCDEF'
def row(name,case,d=None,a=None):
    return dict(id=name,case=case,h=d or {},a=(d or {}) if a is None else a)

def job(root, seed, batch, rows):
    i = len(list(root.glob('job*.json')))
    tmp = root/'new.tmp'
    tmp.write_text(json.dumps(dict(seed=seed,batch=batch,rows=rows,submitted=time.time())))
    tmp.rename(root/f'job{i}.json')
    return i

def launch(root, size, worker='e02_worker.py',target=90):
    folder = root/'scripts/np3o'
    shutil.copy(Path(__file__).with_name(worker),folder/'e02_worker.py')
    if (root/'multi').exists():
        shutil.copy(Path(__file__).with_name('e02b_blocks.py'),folder)
    path = folder/'eval_spin30.py'
    code = path.read_text()
    i = code.index('    from instrument import Recorder')
    j = code.index('    robot = sim.scene',i)
    code = code[:i]+'    import e02_worker\n    policy = e02_worker.wrap(policy)\n'+code[j:]
    code = code.replace('    recorder.finish(ckpt)\n','')
    code = code.replace('    if args.e06:', '''    import e02_worker
    e02_worker.evaluate_jobs(env,runner,args,evaluate,cfg)
    env.env.close()
    return
    if args.e06:''')
    path.write_text(code)
    cmd = [sys.executable,'-u','scripts/np3o/eval_spin30.py','--headless','--target',str(target),'--num_envs',str(size),
           '--seed','22000','--isolate','noise','--trace_dir',str(root),str(root/'base.pt')]
    env = dict(os.environ,PYTHONPATH=str(root/'source/ddt_lab')+os.pathsep+os.getenv('PYTHONPATH',''),NVIDIA_TF32_OVERRIDE='0')
    with (root/'sim.log').open('w') as log:
        subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    root = ROOT/'runs'/sys.argv[1]
    root.mkdir(parents=True)
    prepare(root)
    faults = [(j,v) for j in range(3) for v in (-.1,.1)]
    random.SystemRandom().shuffle(faults)
    (root/'key.json').write_text(json.dumps(dict(zip(CASES,faults))))
    (root/'commit.txt').write_text(digest(root/'key.json'))
    job(root,22000,64,[row(c,c) for c in CASES]+[row('normal','normal')])
    launch(root,768)
