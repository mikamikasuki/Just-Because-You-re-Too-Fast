"""Replay selected empirical results from the supplement.

Requires NumPy and pandas. Run python reproduction/check.py from the checkout.
Place the study's input files at the following paths relative to the checkout:

    analysis/linear-exact.csv
    analysis/probe.csv
    analysis/figure6a.csv
    analysis/distributions.jsonl
    data/physics.jsonl
    reproduction/eligibility.csv
    reproduction/paired-decisions.jsonl.gz
    reproduction/origin-3B.jsonl.gz
    reproduction/transfer.jsonl
"""
from pathlib import Path
from collections import defaultdict
import gzip
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLES = ROOT / 'analysis'
report = {}


def records(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8') as source:
        for line in source:
            yield json.loads(line)


def interval(values, seed):
    sample = np.asarray(values, float)
    draws = np.random.default_rng(seed).choice(sample, (20000, len(sample)))
    return np.percentile(draws.mean(1), [2.5, 97.5])


def reports_and_probes():
    t = pd.read_csv(TABLES/'linear-exact.csv')
    diff = t.linear_optimal_ms - t.scalar_optimal_ms
    np.testing.assert_allclose(diff, t.linear_minus_scalar_ms)
    extrema = np.round([diff.min(), diff.max()], 3)
    assert len(t) == 24 and list(extrema) == [21.569, 21.737]
    report['linear_penalty_ms'] = extrema.tolist()
    p = pd.read_csv(TABLES/'probe.csv')
    assert len(p) == 732
    q = p[p.L == 512].groupby('A')
    peaks = [p.loc[q[col].idxmax(), 'q'].round(2).tolist() for col in ('mean', 'pred')]
    assert peaks[0] == peaks[1] == [1.24, 1.12, 1.08]
    report['probe_peak_loads'] = peaks[0]


def paired():
    d = pd.read_csv(HERE/'eligibility.csv', dtype={'prompt_id': str})
    raw = {r['call_id']: r for r in records(HERE/'paired-decisions.jsonl.gz')}
    assert len(d) == 616 and len(raw) == 1232
    for side in 'os':
        obs = [raw[k] for k in d['call_id_'+side]]
        assert all(x['prompt_id'] == k for x, k in zip(obs, d.prompt_id))
        d[side] = [bool(x['valid'] and x['fibre_safe'] and x['fibre_worst_regret_s'] <= .100000001) for x in obs]
        assert (d[side] == d['type_'+side].eq('pass')).all()
    assert ((d.o | d.s) == d.witness).all()
    grid = d[d.grid]
    assert len(grid) == 56 and grid.witness.sum() == 32
    assert (grid.loc[~grid.witness, 'I_s_s'] > .100000001).all()
    # The paired input fixes feasibility even when an output is invalid.
    assert np.array_equal(d.feasible, d.I_s_s <= .100000001)
    a = d[~d.grid & d.feasible].copy()
    assert (len(a), a.o.sum(), a.s.sum()) == (512, 508, 261)
    a['gap'] = a.o.astype(int) - a.s.astype(int)
    clusters = a.groupby('cluster').gap.mean()
    assert len(clusters) == 13
    ci = interval(clusters, 225)
    assert round(100*clusters.mean(),1) == 37.5
    assert np.round(100*ci, 1).tolist() == [26.2,47.8]
    rows = []
    for k in a.call_id_s:
        r = raw[k]
        if r['valid'] and r['fibre_safe'] and r['fibre_worst_risk_ppm'] == 0 and r['I_zero_s']*1000 > 100+1e-6:
            x, base, opt = 1000*r['fibre_worst_regret_s'], 1000*r['I_s'], 1000*r['I_zero_s']
            rows.append((k, opt-base, x-opt, x-base))
    y = pd.DataFrame(rows, columns=['call_id_s','class_cost_ms','within_zero_ms','excess_s_ms']).set_index('call_id_s')
    fig = pd.read_csv(TABLES/'figure6a.csv').set_index('call_id_s')
    assert len(y) == len(fig) == 210 and set(fig.index) == set(y.index)
    np.testing.assert_allclose(y, fig.loc[y.index,y.columns], atol=1e-8, rtol=0)
    near = abs(y.within_zero_ms)
    assert ((near < .1).sum(), (near < 1).sum()) == (170,178)
    report['policies'] = dict(eligible=len(a), opus=int(a.o.sum()), sonnet=int(a.s.sum()),
        discrete_witnesses=int(grid.witness.sum()), cluster_gap_pp=100*clusters.mean(), interval_pp=(100*ci).tolist(),
        class_failures=len(y), within_one_ms=int((near < 1).sum()))


def display():
    rows = []
    for r in records(HERE/'origin-3B.jsonl.gz'):
        if r['step'] != -1:
            continue
        a = np.asarray(r['logits'])
        p = np.exp(a-a.max())
        p /= p.sum()
        np.testing.assert_allclose(p, r['prob'], atol=1e-12)
        rows.append((r['task'], r['i'], r['z'], r['j'], r['code'], p[r['j']]))
    t = pd.DataFrame(rows,columns=['task','i','z','j','score','mass'])
    assert len(t) == 258*3
    w = t.pivot(index=['task','i','z','j'],columns='score',values='mass')
    assert not w.isna().any().any()
    m = w.groupby(level=[0,1]).mean()
    assert len(m) == 13
    control = (m[-1]+m[1])/2
    effect = m[0]-control
    estimates = np.array([control.mean(),m[0].mean()])*100
    assert estimates.round(1).tolist() == [16.5,52.0]
    report['displayed_zero'] = dict(focal_mass_pct=estimates.tolist(), contrast_pp=100*effect.mean(),
                                    interval_pp=(100*interval(effect,317)).tolist())


def masks(table):
    push = table['task'] == 'push'
    rows = table['results']
    times = np.array([[r['ms'] for r in row] for row in rows])
    load = np.array([[r['load'] for r in row] for row in rows])
    done = np.array([[r.get('inserted',True) and r['time'] < 14.99 and r.get('tilt',0) <= 45
                      for r in row] for row in rows])
    limit = np.array([200]*4 if push else [450,550,650,750])
    safe = done & (load <= limit[:,None])
    best = np.where(safe,times,np.inf).min(axis=1)
    return safe, safe & (times <= best[:,None]+(110 if push else 55))


def shifted():
    base = {(r['task'],r['i']): masks(r) for r in records(ROOT/'data/physics.jsonl')}
    tables = defaultdict(list)
    changed = defaultdict(int)
    empty = nonprefix = 0
    for r in records(HERE/'transfer.jsonl'):
        k = r['task'],r['i']
        s,g = masks(r)
        tables[k].append((s,g))
        changed[k[0]] += int(np.any(g != base[k][1], axis=1).sum())
        empty += int((~g.any(axis=1)).sum())
        nonprefix += int((np.diff(s.astype(int),axis=1)>0).any(1).sum())
    assert len(tables) == 15 and all(len(v)==8 for v in tables.values())
    assert dict(changed) == {'push':30,'asm-chf':112} and (empty,nonprefix) == (37,10)
    rows = []
    for r in records(TABLES/'distributions.jsonl'):
        model,task,i,form,report_type,cell = r['key']
        z = r['zs']
        s = base[task,i][0][z]
        assert (np.diff(s.astype(int),axis=1)<=0).all()
        cutoffs = s.sum(1)-1
        dest = [min([7]+[c for c in cutoffs if c>=j]) for j in range(8)]
        y = np.array(r['least'])
        fast = np.bincount(dest,weights=y,minlength=8)
        np.testing.assert_allclose(s@fast,s@y,atol=1e-10)
        delta = fast - r['original']
        for S,G in tables[task,i]:
            for dv,dh in zip((~S[z])@delta,G[z]@delta):
                rows.append((model,task,i,form,report_type,dv,dh < -1e-7))
    f = pd.DataFrame(rows,columns='model task i form report delta lost'.split())
    bundles = f.groupby(['model','task','i','form','report']).mean()
    assert len(f)==17280 and len(bundles)==450
    risk = 100*bundles.groupby(level='task').delta.mean()
    assert risk.round(2).to_dict() == {'push':-15.00,'asm-chf':.83}
    assert round(100*bundles.lost.mean(),2) == 15.53
    report['contact'] = dict(changed_rows=changed,empty_rows=empty,nonprefix_rows=nonprefix,
        comparisons=len(f),fast_minus_model_pp=risk.to_dict(),lost_hits_pct=100*bundles.lost.mean())


if __name__ == '__main__':
    reports_and_probes()
    paired()
    display()
    shifted()
    print(json.dumps(report, indent=2))
