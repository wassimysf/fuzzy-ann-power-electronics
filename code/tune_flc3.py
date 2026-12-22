"""FLC = robust-PI-equivalent near the origin (inherits PM>=45 deg locally);
only the nonlinear shape (a, b, Ge) is optimised for large-signal performance."""
import numpy as np, json, time
from scipy.optimize import minimize
from tune import J
from controllers import FuzzyPI, PIController
PI0 = PIController()
def make_flc(x, n=81):
    a, b, lge = x
    a = float(np.clip(a, 0.15, 0.85)); b = float(np.clip(b, 0.10, 0.85))
    return FuzzyPI(Ge=10**lge, pin=(-1, -a, 0, a, 1), pout=(-1, -b, 0, b, 1), n=n, equiv=(PI0.Kp, PI0.Ki))
if __name__ == '__main__':
    t0 = time.time(); best = (1e9, None)
    print('robust PI J=%.2f' % J(PIController()))
    for a in (0.3, 0.5, 0.7):
        for b in (0.15, 0.3, 0.5):
            for ge in (2, 4, 8):
                x = np.array([a, b, np.log10(1/ge)]); v = J(make_flc(x))
                if v < best[0]: best = (v, x); print('grid', np.round(x, 3), 'J=%.2f' % v, flush=True)
    res = minimize(lambda x: J(make_flc(x)), best[1], method='Nelder-Mead', options=dict(maxfev=80, xatol=1e-3, fatol=0.02))
    print('FLC-robust', np.round(res.x, 4), 'J=%.3f' % res.fun, '%.0fs' % (time.time()-t0))
    json.dump(dict(x=list(res.x), J=res.fun), open('../data/flc_robust.json', 'w'))
