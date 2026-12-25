"""Rebuild the results tables and plots in generated/. Inputs are relative to this script."""
from pathlib import Path
import os,sys
for key in ('bottleneck','colorama','cffi'):
    try:
        if not getattr(__import__(key),'__file__',None):sys.modules[key]=None
    except ImportError:pass
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.text import Text
D=Path(__file__).resolve().parent
T=D/'tables'; O=D/'generated';O.mkdir(exist_ok=True,parents=True)
try:
    from kernel import apply_figure_style
    apply_figure_style(sizes=(9,8,7))
except ImportError:
    mpl.rcParams.update({'font.family':'sans-serif','font.size':9,'axes.labelsize':9,'axes.titlesize':9,
        'legend.fontsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'axes.spines.top':False,
        'axes.spines.right':False,'legend.frameon':False,'xtick.direction':'out','ytick.direction':'out',
        'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.titleweight':'normal','axes.titlelocation':'left'})
mpl.rcParams.update({'font.sans-serif':['DejaVu Sans'],'savefig.bbox':None,'savefig.dpi':300,
        'text.color':'#142f40','axes.labelcolor':'#142f40','axes.edgecolor':'#567080'})
def export(fig,name,panels):
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    boxes=[(t,t.get_window_extent(renderer)) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    overlap=[(a.get_text(),b.get_text()) for i,(a,x) in enumerate(boxes) for b,y in boxes[i+1:] if x.overlaps(y)]
    for ax in fig.axes:
        tick=set(ax.get_xticklabels(which='both')+ax.get_yticklabels(which='both'))
        for sp in ax.spines.values():
            if sp.get_visible():overlap.extend([(t.get_text(),'spine') for t,b in boxes if t not in tick and b.overlaps(sp.get_window_extent(renderer))])
    assert not overlap,overlap
    for t,b in boxes:
        assert fig.bbox.contains(*b.p0) and fig.bbox.contains(*b.p1),t.get_text()
    fig.savefig(O/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    fig.savefig(O/(name+'.png'),dpi=300)
    for j,area in enumerate(panels):
        fig.savefig(O/(name+f'_{j}.png'),bbox_inches=mpl.transforms.Bbox.from_extents(*area),dpi=200)
    plt.close(fig)

def table(file,lines):
    (O/(file+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
def row(items):return ' & '.join(items)+r'\\'
def frame(n):return r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+n*'r'+r'@{}}'
def get(n):return pd.read_csv(T/(n+'.csv'))
s=get('summary');s=s[(s.scope=='full')&(s.rule=='orig')&(s['mode']=='base')]
sens=get('sensodat');sens=sens[sens.kappa==5]
pairs=get('contrasts')
pairs=pairs[(pairs.scope=='full')&(pairs['mode']=='base')&(pairs.rule=='orig')&(pairs.A=='plan95')&(pairs.B=='direct95')]
assert len(pairs)==10 and (pairs.tp_diff>0).all()
pools=[('CANNIER',[.5,1.,2.,4.]),('Amini',[.05,.1,.2]),('SensoDat',[.05,.1,.2])]
orig=get('unit_means_rev')
orig=orig[orig.tau==.3].groupby(['benchmark','method','budget'])['count'].mean()
hist=get('archive_all30').set_index(['method','budget'])
oracle=get('T1_oracle_summary').set_index(['benchmark','budget'])
methods=['plan95','direct95','plan50','direct50','planMean','directMean','APGAI','RerunK-10','SH','FailRerun','BayesUCB-Cost','Uniform']
names=['Plan 0.95','Direct 0.95','Plan 0.50','Direct 0.50','Mean plan','ScoreCost','APGAI','RerunK-10','Halving','FailRerun','BayesUCB-Cost','Uniform']
def num(ds,m,b):
    if m=='Oracle':
        if ds=='SensoDat':return oracle.at[(ds,b),'oracle_soft_count_mean']
        return s[(s.dataset==ds)&(s.method=='plan95')&(s.budget==b)].oracle.item()
    if m in methods[-3:] or (ds=='SensoDat' and m in ['RerunK-10','APGAI']):
        if ds=='CANNIER':return hist.at[(m,b),'tp']
        return orig.loc[ds,m,b]
    z=sens if ds=='SensoDat' else s[s.dataset==ds]
    return z[(z.budget==b)&(z.method==m)].tp.item()
vals=np.array([[num(d,m,b) for d,B in pools for b in B] for m in methods+['Oracle']])
assert (vals[:-1]<=vals[-1]+1e-7).all()
assert np.allclose(vals[0]-vals[1],np.array([pairs[(pairs.dataset==ds)&(pairs.budget==b)].tp_diff.item()*(30 if ds=='CANNIER' else 1) for ds,BB in pools for b in BB]),atol=1e-5)
lines=[frame(10),r'\toprule',r'& \multicolumn{4}{c}{CANNIER (passes)} & \multicolumn{3}{c}{Amini} & \multicolumn{3}{c}{SensoDat}\\',
       r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}',row(['Policy','0.5','1','2','4']+[r'5\%',r'10\%',r'20\%']*2)]
for i,m in enumerate(names+['Oracle']):
    if i in [0,6,12]:lines.append(r'\midrule')
    if i in [2,4]:lines.append(r'\addlinespace[2pt]')
    text=[]
    for j,v in enumerate(vals[i]):
        f=f'{v:.2f}' if 4<=j<=6 else f'{v:.1f}'
        if i<len(names) and v==vals[:-1,j].max():f=r'\textbf{'+f+'}'
        text.append(f)
    lines.append(row([m]+text))
table('counts',lines+[r'\bottomrule',r'\end{tabular*}'])
lines=[frame(8),r'\toprule',
    r'&\multicolumn{6}{c}{CANNIER, one pass} &\multicolumn{2}{c}{Amini, 10\%}\\',
    r'\cmidrule(lr){2-7}\cmidrule(l){8-9}',row(['Policy','Always','High','Mid','Intermittent','Pooled','Macro','Always','High']),r'\midrule']
for i,m in enumerate(methods[:9]):
    if i==6:lines.append(r'\midrule')
    a=s[(s.dataset=='CANNIER')&(s.method==m)&(s.budget==1)].iloc[0]
    b=s[(s.dataset=='Amini')&(s.method==m)&(s.budget==.10)].iloc[0]
    assert b.tp_mid==0 and np.isclose(a.tp_int,a.tp_high+a.tp_mid)
    lines.append(row([names[i]]+[f'{t:.2f}' for t in [a.tp_always,a.tp_high,a.tp_mid,a.tp_int]]
                     +[f'{t:.1%}'.replace('%',r'\%') for t in [a.tp_int_pooled,a.tp_int_macro]]+[f'{b.tp_always:.2f}',f'{b.tp_high:.2f}']))
lines.extend([r'\midrule',row(['Reference','327','303','145','448','--','--','6','5']),
              row(['Reachable','327','303','113','416','--','--','6','2.08']),r'\bottomrule',r'\end{tabular*}'])
table('classes',lines)

import re,csv
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
v=read(D/'runs/probe_summary.csv')
s=read(D/'records/scale/summary.csv')
z=read(D/'records/audit/all_items.csv')
values={}
for name in ('defer95','defer50','deferMean'):
    q=name[5:]
    label='Defer '+('0.'+q if q.isdigit() else 'mean')
    def get(source,factor):
        return [float(i['other_tp'])*factor for i in v if i['dataset']==source and i['against']==name]
    nums=[round(n,10) for n in get('CANNIER',30)+get('Amini',1)+[float(i['defer']) for i in s if i['rate']==q]]
    assert len(nums)==10
    values[q]=[label]+[f'{n:.2f}' if i in (4,5,6) else f'{n:.1f}' for i,n in enumerate(nums)]
def addrows(f,entries):
    a=f.read_text(encoding='utf8').splitlines()
    b=[]
    for line in a:
        b.append(line)
        for match,q in [('Direct 0.95','95'),('Direct 0.50','50'),('ScoreCost','Mean')]:
            if line.startswith(match+' &') and q in entries:b.append(' & '.join(entries[q])+r'\\')
    assert len(b)==len(a)+len(entries)
    if f.name=='counts.tex':
        ids=[i for i,line in enumerate(b) if line.count('&')==10 and not line.startswith(('Policy','Oracle'))]
        assert len(ids)==15
        content=[re.sub(r'\\textbf\{([0-9.]+)\}',r'\1',b[i][:-2]).split(' & ') for i in ids]
        for k in range(1,11):
            high=max(float(r[k]) for r in content)
            for r in content:
                if float(r[k])==high:r[k]=r'\textbf{'+r[k]+'}'
        for i,r in zip(ids,content):b[i]=' & '.join(r)+r'\\'
    f.write_text('\n'.join(b)+'\n',encoding='utf8')
addrows(O/'counts.tex',values)
from collections import Counter
den=Counter(r['project'] for r in z if 750<int(r['shuffle'])<2500)
hit=Counter()
for r in z:
    if 750<int(r['shuffle'])<2500:hit[r['project']]+=int(r['defer95'])/12
macro=sum(hit[k]/den[k] for k in den)/len(den)
assert len(den)==22 and sum(den.values())==448
def getrow(dataset,b):
    return next(i for i in v if i['dataset']==dataset and i['against']=='defer95' and float(i['budget'])==b)
def classes(dataset,b,n):
    r=getrow(dataset,b)
    tot,inter,mid=[float(r['other_'+key])*n for key in ('tp','tp_int','tp_mid')]
    return [tot-inter,inter-mid,mid,inter]
py=classes('CANNIER',1,30);am=classes('Amini',.1,1)
addrows(O/'classes.tex',{'95':['Defer 0.95']+[f'{i:.2f}' for i in py]+[f'{100*i:.1f}'+r'\%' for i in (py[3]/448,macro)]+[f'{i:.2f}' for i in am[:2]]})
print('deferral rows',values)

from pathlib import Path
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
q=rows(D/'records/routes/review_summary.csv')
lines=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}',r'\toprule',r'Budget & Plan 0.95 & Direct 0.95 & Defer 0.95 & NoPass & Stay & Gain over Defer 0.95\\',r'\midrule']
for b in (.05,.1,.2):
    g={r['method']:r for r in q if r['setting']=='base' and float(r['budget'])==b}
    d=g['defer95'];ns=[float(g[m]['tp']) for m in ['plan95','direct95','defer95','clean','stay']]
    lines.append(' & '.join([str(int(100*b))+r'\%']+[(r'\textbf{'+f'{n:.2f}'+'}' if n==max(ns) else f'{n:.2f}') for n in ns]+['$+%.2f\\ [%.2f,%.2f]$'%tuple(float(d[k]) for k in ('delta','low','high'))])+r'\\')
(O/'routes.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular*}'])+'\n',encoding='utf8')

de=pd.read_csv(D/'runs/probe_summary.csv')
de=de[(de.against=='defer95')&(de.dataset!='Amini32')]
s=pd.read_csv(D/'records/scale/summary.csv').query('rate=="95"').rename(columns=dict(diff='tp_diff',lo='tp_lo',hi='tp_hi'))
s['dataset']='SensoDat'
de=pd.concat([de,s],ignore_index=True)
assert len(de)==10

# One vector file per panel. The manuscript supplies panel titles and labels.
records=[]
for i,(ds,bs) in enumerate(pools):
    fig=plt.figure(figsize=(1.82,1.52),dpi=200)
    ax=fig.add_axes([.215,.255,.762,.715])
    ax.spines['left'].set_visible(False)
    y=np.arange(len(bs))[::-1]
    low,high=[(-3.0,21.5),(-0.42,2.85),(-11.0,122.0)][i]
    ax.vlines(0,-.45,len(bs)-.52,ls=(0,(2,2)),lw=.8,color='#536a75',zorder=0)
    for name,data,off,color,fmt in [('Direct 0.95',pairs,.16,'#126779','o'),('Defer 0.95',de,-.16,'#ac511b','s')]:
        z=data[data.dataset==ds].sort_values('budget')
        assert z.budget.tolist()==bs and low<z.tp_lo.min() and z.tp_hi.max()<high
        x=z.tp_diff.values
        ax.errorbar(x,y+off,xerr=np.vstack([x-z.tp_lo.values,z.tp_hi.values-x]),fmt=fmt,
            ms=3.3,elinewidth=1.05,color=color,capsize=1.8,capthick=.85,label=name)
        for r in z.itertuples():records.append(dict(dataset=ds,budget=r.budget,control=name,diff=r.tp_diff,lo=r.tp_lo,hi=r.tp_hi))
    ax.set_yticks(y,[['0.5×','1×','2×','4×'],['5%','10%','20%'],['5%','10%','20%']][i])
    ax.tick_params(axis='y',length=0,pad=3,labelsize=6.8)
    ax.tick_params(axis='x',length=2.4,pad=2,labelsize=6.8)
    ax.set_ylim(-.52,len(bs)-.42)
    ax.set_xticks([[0,5,10,15,20],[0,1,2],[0,50,100]][i])
    ax.set_xlim(low,high)
    ax.set_xlabel(['Tests per project','Routes per order','Scenarios per fit'][i],fontsize=7.6,labelpad=2.5)
    leg=ax.legend(loc='upper right',frameon=True,facecolor='white',framealpha=.94,edgecolor='#d0dce2',
                  ncol=1,borderaxespad=.18,borderpad=.22,handlelength=1.05,handletextpad=.35,fontsize=6.6,labelspacing=.18)
    leg.get_frame().set_linewidth(.5)
    export(fig,'gains-'+ds.lower(),[])
pd.DataFrame(records).to_csv(O/'differences.csv',index=False)

cost=pd.read_csv(D/'time_accounting.csv')
assert len(cost)==2976
roles=['first','before','after']
for k in roles:cost[k]=100.*cost[k+'_s']/cost.total
assert np.allclose(cost[roles].sum(axis=1),100)
diag=[];out=[]
pal=['#a9c9df','#bb6124','#133e57']
for j,ds in enumerate(['CANNIER','Amini']):
    fig=plt.figure(figsize=(2.75,1.26),dpi=200)
    ax=fig.add_axes([.253,.205,.690,.755])
    z=cost[(cost.project=='Amini')==(j==1)].groupby(['method','seed' if j else 'project'])[roles].mean()
    for i,m in enumerate(['plan95','direct95']):
        v=z.loc[m].mean().values
        out.append(dict(dataset=ds,method=m,**dict(zip(roles,v))))
        offset=0
        for k,value in enumerate(v):
            ax.barh(1-i,value,.55,left=offset,color=pal[k],edgecolor='none',zorder=2)
            offset+=value
        assert abs(offset-100)<1e-7
    delta=(z.loc['plan95']-z.loc['direct95']).values
    res=delta[np.random.default_rng(20261220).integers(len(delta),size=(10000,len(delta)))].mean(1)
    for i,col in enumerate(roles):
        lo,hi=np.quantile(res[:,i],[.025,.975])
        diag.append(dict(dataset=ds,quantity=col,mean=delta[:,i].mean(),lo=lo,hi=hi))
    ax.set_yticks([1,0],['Plan 0.95','Direct 0.95'],fontsize=7.6)
    ax.tick_params(axis='y',length=0,pad=4);ax.spines['left'].set_visible(False)
    ax.set_ylim(-.52,2.22);ax.set_xlim(0,100)
    ax.set_xticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
    ax.vlines([25,50,75],-.52,1.42,color='#d8e1e6',lw=.65,zorder=0)
    leg=ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(pal,['First run','After passes only','After a failure'])],
           ncol=2,loc='upper left',bbox_to_anchor=(0.0,1.02),borderaxespad=.05,borderpad=.15,
           columnspacing=.8,handlelength=1.0,handletextpad=.4,fontsize=6.7,frameon=False,labelspacing=.2)
    fig.canvas.draw()
    assert leg.get_window_extent().y0>ax.transData.transform((0,1.35))[1]
    export(fig,'spending-'+ds.lower(),[])
pd.DataFrame(out).to_csv(O/'cost_shares.csv',index=False)
pd.DataFrame(diag).to_csv(O/'cost_differences.csv',index=False)
print('Five independent plot panels generated. Verified plot text and legend positions.')


# Table 6. Reconstruct fixed-budget comparisons from the project/order records.
prices=pd.concat([pd.read_csv(f) for f in sorted((D/'records/prices/parts').glob('*.csv'))],ignore_index=True)
pstats=pd.read_csv(D/'records/prices/summary.csv')
lines=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}',r'\toprule',
       row(['Order','Added cost','Plan 0.95','Direct 0.95','Defer 0.95',r'Gain over Defer 0.95']),r'\midrule']
for env,a in [('shuffle',0),('shuffle',1),('shuffle',9),('ordinary',0)]:
    subset=prices[(prices.environment==env)&(prices.alpha==a)&(prices.budget==2)]
    assert subset.groupby(['method','project']).size().eq(12).all()
    means=subset.groupby(['project','method']).tp.mean().unstack()
    assert len(means)==30
    v=means[['plan95','direct95','defer95']].mean()
    t=pstats[(pstats.environment==env)&(pstats.alpha==a)&(pstats.budget==2)&(pstats.rate=='95')].iloc[0]
    np.testing.assert_allclose(v,[t.plan,t.direct,t.defer])
    np.testing.assert_allclose(v.iloc[0]-v.iloc[2],t.vs_defer)
    ix=np.random.default_rng(20261220).integers(30,size=(10000,30))
    delta=(means.plan95-means.defer95).values
    np.testing.assert_allclose(np.quantile(delta[ix].mean(axis=1),[.025,.975]),[t.defer_lo,t.defer_hi])
    def signed(x):return ('-' if x<0 else '')+format(round(abs(x)+1e-10,2),'.2f')
    lines.append(row(['Shuffled' if env=='shuffle' else 'Ordinary',['0',r'$\bar c$' if a==1 else r'$9\bar c$'][int(a>0)]]+[signed(x) for x in v]+[r'$+'+signed(t.vs_defer)+r'\ ['+signed(t.defer_lo)+','+signed(t.defer_hi)+']$']))
table('context',lines+[r'\bottomrule',r'\end{tabular*}'])

# Table 7. Sum counts over projects, average over 12 orders.
cases=pd.read_csv(D/'runs/cases_runs.csv')
raw=pd.concat([pd.read_csv(D/'runs/full_runs.csv'),cases[(cases.scope=='full')&(cases['mode']=='base')]],ignore_index=True)
lines=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrr@{}}',r'\toprule',
       row(['Pool','Projection','Rule','Reachable','Direct 0.95','Plan 0.95','Plan 0.50','Mean plan'])]
for ds,b in [('Amini',.10),('CANNIER',1.)]:
    lines.append(r'\midrule')
    for rule in ['orig','integer','hyper']:
        r=raw[(raw.project=='Amini')==(ds=='Amini')]
        r=r[(r.budget==b)&(r.rule==rule)]
        cols=['direct95','plan95','plan50','planMean']
        rr=r[r.method.isin(cols)]
        assert len(rr)==4*12*(1 if ds=='Amini' else 30)
        assert not rr.duplicated(['method','seed','project']).any()
        g=rr.groupby('method')[['tp','reachable']].sum().loc[cols]/12
        assert g.reachable.nunique()==1
        lines.append(row([ds if rule=='orig' else '', 'Fractional' if rule=='orig' else 'Integer',
            'Hypergeometric' if rule=='hyper' else 'Hoeffding',f'{g.reachable.iloc[0]:.2f}']+[f'{x:.2f}' for x in g.tp]))
table('sensitivity',lines+[r'\bottomrule',r'\end{tabular*}'])
for name in ['routes.tex','counts.tex','classes.tex','context.tex','sensitivity.tex']:
    assert (O/name).read_text(encoding='utf8').strip()==(D/'paper'/name).read_text(encoding='utf8').strip(),name
print('All five numerical tables match the manuscript.')

