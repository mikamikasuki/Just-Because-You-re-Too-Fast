"""Run the Figure 1 pushing example with Python 3.10+ (standard library only).

Run python examples/policy_sets.py, or pass a JSON file with the same fields
as the published example below to evaluate a custom finite policy table.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
from math import isfinite
import json,argparse

class PolicyTable:
    """Each column is one fixed policy, possibly a local feedback law.
    No additional random mixtures of columns are included in the inner optimization."""
    def __init__(self,worlds,policies,beta,eta_ms):
        rows=worlds
        self.rows=rows
        self.p=list(policies)
        self.beta=beta
        self.eta=eta_ms
        if not rows or not self.p or len(set(self.p))!=len(self.p):
            raise ValueError('Supply a nonempty table with distinct policy identifiers')
        if not 0<=beta<=1 or not (isfinite(eta_ms) and eta_ms>=0):
            raise ValueError('Check the risk budget and time tolerance')
        self.safe=[];self.G=[];self.V=[];self.regret=[]
        for row in rows:
            t,r=row['time_ms'],row['risk']
            if len(t)!=len(self.p) or len(r)!=len(t) or not all(isfinite(v) and v>=0 for v in t) or not all(0<=v<=1 for v in r):
                raise ValueError('Provide a finite time and a risk probability for every policy')
            safe={j for j,v in enumerate(r) if v<=beta}
            if not safe:raise ValueError('A world has no informed safe comparator')
            V=min(t[j] for j in safe)
            self.safe.append(safe);self.V.append(V)
            self.regret.append([v-V for v in t])
            self.G.append({j for j in safe if t[j]-V<=eta_ms})

    def fibre(self,zs,chosen=None,restricted=None):
        """Indices zs pick worlds. chosen and restricted use policy IDs, not indices."""
        zs=list(zs)
        if not zs or not all(0<=i<len(self.rows) for i in zs):raise ValueError('Empty or unknown fibre')
        safe=set.intersection(*(self.safe[i] for i in zs))
        hits=set.intersection(*(self.G[i] for i in zs))
        loss={j:max(self.regret[i][j] for i in zs) for j in sorted(safe)}
        I=min(loss.values(),default=float('inf'))
        assert bool(hits)==(I<=self.eta)
        out=dict(worlds=zs,I_ms=I if safe else None,common_safe=bool(safe),sufficient=bool(hits),
                 best=[self.p[j] for j in loss if loss[j]==I],acceptable=[self.p[j] for j in sorted(hits)])
        if chosen is not None:
            j=self.p.index(chosen)
            out.update(chosen=chosen,chosen_safe=j in safe)
            if j not in safe:return out
            out.update(L_ms=loss[j],U_ms=loss[j]-I)
            if restricted is not None:
                ids={self.p.index(k) for k in restricted}
                if j not in ids:raise ValueError('The policy must belong to the stated class')
                ID=min(loss[k] for k in safe & ids)
                out.update(restriction_ms=ID-I,choice_ms=loss[j]-ID)
        return out

    def report(self,labels):
        if len(labels)!=len(self.rows):raise ValueError('One label per world required')
        groups=defaultdict(list)
        for i,y in enumerate(labels):groups[y].append(i)
        cells=[dict(label=y,**self.fibre(ix)) for y,ix in groups.items()]
        worst=max(c['I_ms'] for c in cells) if all(c['common_safe'] for c in cells) else None
        return dict(labels=list(labels),worst_ms=worst,sufficient=all(c['sufficient'] for c in cells),cells=cells)

    def decode(self,zs,targets):
        """Output randomness over ordered policies. Order is the order of columns.
        Raises on empty/non-interval hits or safety not a prefix ending at the upper hit."""
        zs=list(zs);n=len(self.p)
        if not zs or len(targets)!=len(zs) or not all(0<=t<=1 for t in targets):
            raise ValueError('Provide one hit probability per world on this fibre')
        bands=[]
        for i,h in zip(zs,targets):
            g=self.G[i]
            if not g or g!=set(range(min(g),max(g)+1)) or self.safe[i]!=set(range(max(g)+1)):
                raise ValueError('This decoder needs nonempty ordered hits and safety prefixes ending at the upper hits')
            bands.append((min(g),max(g),h))
        # D[j] is the weight of the heaviest packing beginning at or above j.
        D=[0.0]*(n+1)
        for j in reversed(range(n)):
            D[j]=max([D[j+1]]+[h+D[b+1] for a,b,h in bands if a==j])
        if D[0]>1+1e-12:return dict(feasible=False,required_mass=D[0])
        mass=D[0];D[0]=1
        q=[max(0,D[j]-D[j+1]) for j in range(n)]
        ends=sorted({b for a,b,h in bands}|{n-1})
        fast=[0.0]*n
        for j,w in enumerate(q):fast[next(e for e in ends if e>=j)]+=w
        def score(p):
            rates=[sum(p[a:b+1]) for a,b,_ in bands]
            assert abs(sum(p)-1)<1e-10 and all(v>=h-1e-10 for v,h in zip(rates,targets))
            return dict(prob=p,hits=rates,unsafe=[sum(p[b+1:]) for _,b,_ in bands],
                        time_ms=[sum(u*v for u,v in zip(self.rows[i]['time_ms'],p)) for i in zs])
        slow,high=score(q),score(fast)
        assert all(abs(a-b)<1e-10 for a,b in zip(slow['unsafe'],high['unsafe']))
        ordered=all(all(a>=b for a,b in zip(self.rows[i]['time_ms'],self.rows[i]['time_ms'][1:])) for i in zs)
        return dict(feasible=True,required_mass=mass,least=slow,upper_endpoint=high,time_optimal_if_nonincreasing=ordered)

def run(case):
    t=PolicyTable(case['worlds'],case['policies'],case['beta'],case['eta_ms'])
    out=dict(policy_order=t.p,V_ms=t.V,acceptable=[[t.p[j] for j in sorted(g)] for g in t.G],
             reports={name:t.report(v) for name,v in case.get('reports',{}).items()},
             controllers=[t.fibre(**f) for f in case.get('controllers',[])],
             decoders=[t.decode(**f) for f in case.get('decoders',[])])
    if case.get('enumerate_one_bit',False):
        if len(t.rows)>15:raise ValueError('Exhaustive one-bit example supports at most 15 worlds')
        out['one_bit']=[t.report([0,*bits]) for bits in product([0,1],repeat=len(t.rows)-1) if any(bits)]
    return out

def pushing_example():
    """The simulated four-surface table in Figure 1 and Supplement A.1."""
    return dict(
        worlds=[
            dict(world=0.12, time_ms=[3200, 2218, 1755, 1496, 1337, 1241, 1179, 1145], risk=[0, 0, 0, 1, 1, 1, 1, 1]),
            dict(world=0.18, time_ms=[3176, 2183, 1702, 1429, 1260, 1150, 1076, 1026], risk=[0, 0, 0, 0, 1, 1, 1, 1]),
            dict(world=0.28, time_ms=[3165, 2158, 1671, 1383, 1203, 1080, 1000, 940], risk=[0, 0, 0, 0, 0, 1, 1, 1]),
            dict(world=0.44, time_ms=[3163, 2149, 1646, 1357, 1170, 1044, 952, 890], risk=[0, 0, 0, 0, 0, 0, 0, 1]),
        ],
        policies=[100, 150, 200, 250, 300, 350, 400, 450],
        beta=0,
        eta_ms=110,
        reports={'none': [0, 0, 0, 0], 'adjacent': [0, 0, 1, 1], 'crossed': [0, 1, 0, 1], 'full': [0, 1, 2, 3]},
        controllers=[{'zs': [0, 1, 2, 3], 'chosen': 100, 'restricted': [100, 150]}, {'zs': [0, 1, 2, 3], 'chosen': 150, 'restricted': [100, 150]}, {'zs': [0, 1, 2, 3], 'chosen': 300}],
        decoders=[{'zs': [0, 1, 2, 3], 'targets': [0.25, 0.25, 0.25, 0.25]}, {'zs': [0, 1, 2, 3], 'targets': [0.3, 0.3, 0.3, 0.3]}],
        enumerate_one_bit=True,
    )

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, help="JSON policy table")
    path = parser.parse_args().file
    case = pushing_example() if path is None else json.loads(path.read_text(encoding="utf8"))
    print(json.dumps(run(case), indent=2, allow_nan=False))