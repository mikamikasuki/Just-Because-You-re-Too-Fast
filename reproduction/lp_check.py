"""Compare the finite-grid formulas with independent HiGHS problems.

Requires NumPy, pandas and SciPy. Run python reproduction/lp_check.py with
data/physics.jsonl and analysis/distributions.jsonl in the checkout.
"""
from check import ROOT, TABLES, records, masks
from scipy.optimize import linprog
import numpy as np
import json


def solve(objective, matrix, bounds):
    n = len(objective)
    r = linprog(objective, A_ub=matrix, b_ub=bounds, A_eq=np.ones((1,n)), b_eq=[1.0],
                bounds=(0, None), method="highs",
                options={"primal_feasibility_tolerance":1e-9, "dual_feasibility_tolerance":1e-9})
    if not r.success:
        raise ValueError(r.message)
    return r.fun


def main():
    tables = {(r['task'],r['i']): r for r in records(ROOT/'data/physics.jsonl')}
    risk_error, time_error = [], []
    for row in records(TABLES/'distributions.jsonl'):
        model,task,i,form,report,cell = row['key']
        table = tables[task,i]
        z = row['zs']
        safe,hit = masks(table)
        s = safe[z]
        h = hit[z].astype(float)
        u = 1.-s
        t = np.array([[e['ms'] for e in w] for w in table['results']])[z].mean(0)
        p = np.array(row['original'])
        n = len(p)
        # Rebuild the minimum-tail law by weighted interval packing.
        need = h@p
        intervals = [np.flatnonzero(g) for g in h]
        tail = np.zeros(n+1)
        for j in reversed(range(n)):
            tail[j] = max([tail[j+1]]+[v+tail[b[-1]+1] for b,v in zip(intervals,need) if b[0]==j])
        assert tail[0] <= 1+1e-9
        tail[0] = 1.
        y = -np.diff(tail)
        np.testing.assert_allclose(y, row['least'], atol=1e-9, rtol=0)
        opt = solve(u.mean(0), -h, -need)
        risk_error.append(abs(opt-u.mean(0)@y))
        cuts = s.sum(1)-1
        move = [min([n-1]+[c for c in cuts if c>=j]) for j in range(n)]
        fast = np.bincount(move, weights=y, minlength=n)
        prefix = np.tril(np.ones((n,n)))
        for xi in (0,.05,1):
            q = np.diff(np.r_[0,np.maximum(np.cumsum(fast), np.cumsum(p)-xi)])
            assert q.min() >= -1e-9 and abs(q.sum()-1) < 1e-9
            assert np.all(h@q >= need-1e-9) and np.max(np.abs(u@(q-y)))<1e-9
            objective = solve(t/1000, np.vstack([-h,u,-prefix]), np.r_[-need,u@y,xi-np.cumsum(p)])
            time_error.append(abs(objective*1000-t@q))
    assert len(risk_error)==990 and max(risk_error)<1e-9
    assert len(time_error)==2970 and max(time_error)<1e-6
    print(json.dumps(dict(nominal_LPs=len(risk_error),max_absolute_risk_difference=max(risk_error),
                          prefix_LPs=len(time_error),max_absolute_time_difference_ms=max(time_error)),indent=2))


if __name__ == '__main__':
    main()
