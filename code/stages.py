"""Cost-aware successive halving adaptation. Use exactly the same selector on both datasets."""
from common import *
from concurrent.futures import ProcessPoolExecutor

def stages(alive,score,rng,stats):
    """Fixed randomized round robin, cumulative 1,3,9,... Promote the best third.
    The stack holds (group in original order, attained depth). No future inputs."""
    group=rng.permutation(len(alive))
    depth=0; stack=[]
    while True:
        if not len(group):
            if not stack:return
            group,depth=stack.pop();stats[0]+=1
        target=max(1,3*depth)
        for _ in range(depth,target):
            group=group[alive[group]]
            if not len(group):break
            for i in group:yield int(i)
        group=group[alive[group]]; depth=target
        if len(group)>1:
            keep=np.zeros(len(group),bool)
            keep[np.argsort(-score[group],kind='stable')[:(len(group)+2)//3]]=True
            stack.append((group[~keep],depth))
            group=group[keep]
