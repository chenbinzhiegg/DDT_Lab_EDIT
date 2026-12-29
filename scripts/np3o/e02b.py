"""Run E02-B, or submit an independently proposed round to its queue."""
import json,random,sys
from e02 import CASES,ROOT,prepare,digest,job,row,launch
from e02_round import controls


def start(root):
    root.mkdir(parents=True)
    prepare(root)
    (root/'multi').touch()
    faults = [(j,v) for j in range(3) for v in (-.1,.1)]
    random.SystemRandom().shuffle(faults)
    (root/'key.json').write_text(json.dumps(dict(zip(CASES,faults))))
    (root/'commit.txt').write_text(digest(root/'key.json'))
    job(root,22000,64,[row(c,c) for c in CASES]+[row('normal','normal')])
    controls(root)
    launch(root,768)


def propose(root, data):
    assert not (root/'job13.json').exists()
    rows = []
    for c,(j,h,a,*extra) in zip(CASES,data,strict=True):
        assert len(extra)==7 and j in range(36)
        rows.append(dict(row('llm'+c,c,{j:h},{j:a}),multi=[j,*extra]))
    print(job(root,22001,64,rows))


if __name__=='__main__':
    root = ROOT/'runs'/sys.argv[1]
    if len(sys.argv)==2:
        start(root)
    else:
        propose(root,json.loads(sys.argv[2]))
