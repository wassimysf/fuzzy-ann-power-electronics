"""Simulation-based robust tuning (same objective & budget for PI and FLC)."""
import numpy as np, sys, json, time
from scipy.optimize import minimize
from controllers import PIController, FuzzyPI
from harness import simulate, metrics
from plant import P
Rn = P['Rn']

SCEN = [  # (Vin0, Lf, Cf, events) training scenarios
    (24.0, 1.0, 1.0, [(0.005, dict(R=Rn)), (0.035, dict(R=4*Rn))]),
    (18.0, 1.3, 0.7, [(0.005, dict(R=Rn)), (0.035, dict(R=4*Rn))]),
    (30.0, 0.7, 1.3, [(0.005, dict(R=Rn)), (0.035, dict(R=4*Rn))]),
    (24.0, 1.0, 1.0, [(0.005, dict(Vin=18.0)), (0.035, dict(Vin=30.0))]),
]
def J(ctrl, startup=False):
    tot = 0.0
    if startup:   # cold start-up from the input voltage at half load (included for all controllers)
        r = simulate(ctrl, 0.03, [], R0=2*Rn, init='cold')
        tot += metrics(r, 0.0, 0.03)['iae'] - 23.0 + 20*max(0, r['v'].max() - 48.0 - 2.0)
    for Vin0, Lf, Cf, ev in SCEN:
        R0 = 2*Rn if 'R' in ev[0][1] else Rn
        r = simulate(ctrl, 0.065, ev, Lf=Lf, Cf=Cf, Vin0=Vin0, R0=R0)
        m1 = metrics(r, 0.005, 0.035); m2 = metrics(r, 0.035, 0.065)
        tail = r['v'][-1000:]                       # last 20 ms -> limit cycle check
        osc = tail.max() - tail.min()
        tot += m1['iae'] + m2['iae'] + 200*max(0, osc - 0.25) + 50*max(0, max(m1['dev'], m2['dev']) - 12)
        if not np.isfinite(tot): return 1e6
    return tot

def make_flc(x, n=81):
    a, b, lge, lgde, lgdu = x
    a = float(np.clip(a, 0.15, 0.85)); b = float(np.clip(b, 0.15, 0.85))
    return FuzzyPI(Ge=10**lge, Gde=10**lgde, Gdu=10**lgdu, pin=(-1, -a, 0, a, 1),
                   pout=(-1, -b, 0, b, 1), n=n)

if __name__ == '__main__':
    which = sys.argv[1]
    t0 = time.time()
    if which == 'pi':
        pi0 = PIController()
        f = lambda x: J(PIController(Kp=10**x[0], Ki=10**x[1]))
        x0 = np.log10([pi0.Kp, pi0.Ki])
        print('analytic PI J=%.2f' % f(x0))
        res = minimize(f, x0, method='Nelder-Mead', options=dict(maxfev=120, xatol=1e-3, fatol=0.05))
        print('PI-opt', 10**res.x, res.fun, '%.0fs' % (time.time()-t0))
        json.dump(dict(Kp=10**res.x[0], Ki=10**res.x[1], J=res.fun), open('../data/pi_opt.json', 'w'))
    else:
        best = (1e9, None)
        rng = np.random.default_rng(1)
        # coarse random search then Nelder-Mead refinement
        for trial in range(40):
            x = np.array([rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75), np.log10(1/rng.uniform(1.5, 8)),
                          rng.uniform(-0.5, 1.5), rng.uniform(-1.8, -0.6)])
            v = J(make_flc(x))
            if v < best[0]: best = (v, x); print('rs %d J=%.2f x=%s' % (trial, v, np.round(x, 3)), flush=True)
        res = minimize(lambda x: J(make_flc(x)), best[1], method='Nelder-Mead',
                       options=dict(maxfev=160, xatol=1e-3, fatol=0.05))
        print('FLC-opt', res.x, res.fun, '%.0fs' % (time.time()-t0))
        json.dump(dict(x=list(res.x), J=res.fun), open('../data/flc_opt.json', 'w'))
