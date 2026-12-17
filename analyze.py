"""Aggregate the study by seed. Generate all tables and charts without simulation."""
import csv
from statistics import NormalDist
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from study import OUT, E, U, S, GAPS, EPS, TIMES, SEEDS

Z = NormalDist().inv_cdf(.975)
ADJ = NormalDist().inv_cdf(1-.05/16)


def load():
    groups = {}
    with (OUT/'runs.csv').open() as f:
        for r in csv.DictReader(f):
            key = float(r['gap']), r['policy'], float(r['epsilon'] or 0), int(r['T'])
            seed = int(r['seed'])
            by_seed = groups.setdefault(key, {})
            assert seed not in by_seed
            by_seed[seed] = float(r['regret']), float(r['optimal_rate'])
    assert len(groups) == 36 and all(set(x) == set(SEEDS) for x in groups.values())
    return {k: np.array([v[i] for i in SEEDS]) for k,v in groups.items()}


def stats(x, z=Z):
    m, sd = x.mean(), x.std(ddof=1)
    se = sd / np.sqrt(len(x))
    return m, sd, se, m-z*se, m+z*se


def key(g, a, t=1000):
    return g, a, .1 if a == E else 0, t


def export(name, header, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


def tables(data):
    rows = [(g,a,e or '',t,len(x),label,*stats(x[:,j]))
            for (g,a,e,t),x in data.items()
            for j,label in enumerate(('regret','optimal_rate'))]
    export('summary.csv','gap policy epsilon T n metric mean sd se low95 high95', rows)
    contrasts = []
    pairs = [('H1',.3,t,U,E) for t in TIMES[2:]]
    pairs += [('H2',g,1000,a,b) for g in (.02,.01) for a,b in ((E,S),(S,U))]
    for h,g,t,a,b in pairs:
        d = data[key(g,a,t)][:,0] - data[key(g,b,t)][:,0]
        contrasts.append((h,g,t,a,b,*stats(d),*stats(d,ADJ)[-2:]))
    export('contrasts.csv','test gap T left right mean sd se low95 high95 simultaneous_low simultaneous_high', contrasts)
    lo,hi = np.array([r[-2:] for r in contrasts]).T
    print('H1', 'supported' if lo[0]>0 and min(hi[1:4])<0 else
          'contradicted' if hi[0]<0 or min(lo[1:4])>0 else 'inconclusive')
    print('H2', 'supported' if max(hi[4:])<0 else
          'contradicted' if max(lo[4:])>0 else 'inconclusive')


def charts(data):
    colors = ['#006D77','#BA4B21','#574DA0']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#94a3b8','text.color':'#152f47',
                         'axes.labelcolor':'#152f47','axes.titlelocation':'left'})
    def panel():
        fig, ax = plt.subplots(1,2,figsize=(9,3.45),layout='constrained')
        for x in ax:
            x.grid(axis='y', color='#e1e8ec', linewidth=.65)
            x.set_axisbelow(True)
        return fig, ax

    def line(ax,x,ys,label,i,z=Z):
        m,_,se,*_ = np.array([stats(y) for y in ys]).T
        ax.errorbar(x,m,yerr=z*se,label=label,color=colors[i],marker='os^'[i],
                    lw=1.7,capsize=3,markersize=5)

    def save(fig,name):
        fig.savefig('figures/'+name+'.png',dpi=220)
        plt.close(fig)

    fig,(l,r) = panel()
    for i,a in enumerate((E,U)):
        line(l,TIMES,[data[key(.3,a,t)][:,0] for t in TIMES],a,i)
    l.set(xscale='log',yscale='log',xlabel='Rounds (log scale)')
    l.set_xticks(TIMES,['100','500','1k','5k','10k','50k'])
    l.minorticks_off()
    l.set_title('Mean cumulative regret (log scale)')
    l.legend(frameon=False)
    r.axhline(0,color='#25394c',lw=1)
    ds = [data[key(.3,U,t)][:,0]-data[key(.3,E,t)][:,0] for t in TIMES[2:]]
    r.set_yscale('symlog',linthresh=10)
    for j,y in enumerate(ds):
        m,_,se,*_ = stats(y)
        r.errorbar(j,m,ADJ*se,fmt='o',color=colors[1],capsize=5)
        r.annotate(f'{m:+.1f}',(j,m),xytext=(0,11),textcoords='offset points',ha='center')
    r.set_xticks(range(4),['1k','5k','10k','50k'])
    r.set(xlim=(-.45,3.45),ylim=(-3000,16),xlabel='Rounds')
    r.set_yticks([-1000,-100,-10,0,10],['−1,000','−100','−10','0','10'])
    r.set_title('UCB1 minus ε-greedy (symmetric log)')
    save(fig,'horizon')

    fig,axes = panel()
    for j,ax in enumerate(axes):
        for i,a in enumerate((E,U,S)):
            line(ax,range(6),[data[key(g,a)][:,j]*(100 if j else 1) for g in GAPS],a,i)
        ax.set_xticks(range(6),[f'{g:.2f}' for g in GAPS])
        ax.set_xlabel('Gap Δ (ordered settings)')
        ax.set_title(['Mean cumulative regret','Best-arm pulls (%)'][j])
    axes[1].legend(frameon=False,fontsize=9)
    save(fig,'gap')

    fig,axes = panel()
    for i,(ax,g) in enumerate(zip(axes,(.3,.02))):
        line(ax,EPS,[data[g,E,e,1000][:,0] for e in EPS],E,i)
        ax.set_xticks(EPS,[f'{e:.2f}' for e in EPS])
        ax.set_xlabel('Exploration probability ε')
        ax.set_title(f'Mean regret at Δ = {g:.2f}')
    save(fig,'sensitivity')


if __name__ == '__main__':
    data = load()
    tables(data)
    charts(data)
