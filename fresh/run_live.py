"""Run from the workspace, using an isolated import path with only pinned local dependencies."""
from pathlib import Path
import sys,json,hashlib,sqlite3,os,csv,random,subprocess,time,zipfile,datetime
B=Path(__file__).resolve().parent
V=B/'vendor'
O=B/'live';O.mkdir(exist_ok=True)
PY=os.environ.get('CONTEXT_PY38','python')
def tasks():
    with (B.parent/'data/actions.csv').open(encoding='utf8',newline='') as f:
        jobs=[dict(j,target=int(j['target']),predecessor=int(j['predecessor'])) for j in csv.DictReader(f)]
    pins=json.loads((V/'subjects.json').read_text())
    for proj,repo in [('loguru','Delgan/loguru'),('graphene','graphql-python/graphene')]:
        with zipfile.ZipFile(V/(proj+'.zip')) as z:
            assert z.comment.decode()==pins[repo][0]
            assert all(j['commit']==pins[repo][0] for j in jobs if j['project']==proj)
            for n in z.namelist():
                if n.endswith('.py') and n.split('/',1)[1]!='setup.py':
                    assert z.read(n)==(V/proj/n.split('/',1)[1]).read_bytes()
    return jobs
def execute(job):
    args=([job['prefix']] if job['prefix'] else [])+[job['nodeid']]
    cmd=[PY,'-I','-B','-S',str(B/'worker.py'),*args]
    t0=time.perf_counter_ns()
    r=subprocess.run(cmd,cwd=V/job['project'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=45)
    wall=(time.perf_counter_ns()-t0)/1e9
    text=r.stdout.decode(errors='replace')
    if 'CAPTURE:' not in text:raise ValueError(text[-1800:])
    rc,phases=json.loads(text.rsplit('CAPTURE:',1)[1].strip())
    ok=[(a[0],a[1]) for a in phases]==[(i,p) for i in args for p in ['setup','call','teardown']]
    ok=ok and all(a[2]=='passed' for a in phases if a[0]!=job['nodeid'] or a[1]!='call')
    if not ok or rc!=r.returncode or rc not in [0,1] or phases[-2][2] not in ['passed','failed'] or rc!=int(phases[-2][2]=='failed'):
        raise ValueError(text[-1900:])
    return dict(y=rc,wall_s=wall,pytest_s=sum(a[3] for a in phases),prefix_s=sum(a[3] for a in phases[:-3]),
        target_s=sum(a[3] for a in phases[-3:]),call_s=phases[-2][3],failure=phases[-2][-1],trace=json.dumps(phases))
def run():
    jobs=tasks();assert len(jobs)==42
    if '--check' in sys.argv:
        for j in jobs:
            if j['target'] in (330,262):
                row=execute(j);print(j['project'],j['condition'],row['y'],round(row['wall_s'],3),row['failure'],flush=True)
        return
    f=O/'runs.csv'
    done=[]
    if f.exists():
        with f.open(encoding='utf8',newline='') as h:done=list(csv.DictReader(h))
    for rep in range(1,21):
        batch=jobs.copy();random.Random(61000+rep).shuffle(batch)
        for jno,job in enumerate(batch):
            idx=(rep-1)*42+jno
            if idx<len(done):
                assert all(str(done[idx][k])==str(v) for k,v in job.items());continue
            try:rec=execute(job)
            except Exception as e:
                with (O/'invalid.log').open('a',encoding='utf8') as h:h.write(str((idx,job,e))+'\n')
                raise
            row=dict(position=idx,block=rep,phase='replay' if rep<=15 else 'holdout',**job,**rec)
            with f.open('a',encoding='utf8',newline='') as h:
                w=csv.DictWriter(h,fieldnames=list(row))
                if idx==0:w.writeheader()
                w.writerow(row)
        print('completed block',rep,rep*42,'executions',flush=True)
if __name__=='__main__':run()
