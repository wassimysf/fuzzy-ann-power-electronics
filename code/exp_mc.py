"""Monte-Carlo robustness test on unseen random converters/operating points."""
import numpy as np, sys, pickle, time
from harness import simulate, metrics
from ctrl_set import make
from plant import P
Rn = P['Rn']
def cases(n=150, seed=2024):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        out.append(dict(Lf=rng.uniform(0.7, 1.3), Cf=rng.uniform(0.7, 1.3), Vin0=rng.uniform(18, 30),
                        R0=Rn/rng.uniform(0.25, 1.0), R1=Rn/rng.uniform(0.25, 1.0), Vin1=rng.uniform(18, 30)))
    return out
if __name__ == '__main__':
    name = sys.argv[1]; noise = (0.03, 0.02) if len(sys.argv) > 2 else (0.0, 0.0)
    res = []; t0 = time.time()
    for j, c in enumerate(cases()):
        ctrl = make(name)
        r = simulate(ctrl, 0.065, [(0.005, dict(R=c['R1'])), (0.035, dict(Vin=c['Vin1']))], Lf=c['Lf'], Cf=c['Cf'],
                     Vin0=c['Vin0'], R0=c['R0'], noise=noise, seed=j)
        m1 = metrics(r, 0.005, 0.035); m2 = metrics(r, 0.035, 0.065)
        tail = r['v'][-500:]; osc = np.ptp(tail); off = abs(48 - tail.mean())
        res.append(dict(case=c, m1=m1, m2=m2, osc=osc, off=off, ok=(osc < 0.3 + 6*noise[1]) and off < 0.2))
    pickle.dump(res, open('../data/mc_%s%s.pkl' % (name, '_noise' if noise[0] else ''), 'wb'))
    iae = np.array([x['m1']['iae'] + x['m2']['iae'] for x in res]); ok = np.array([x['ok'] for x in res])
    dev = np.array([x['m1']['dev'] for x in res])
    print('%-7s noise=%s  stable %d/%d  IAE median %.2f  p95 %.2f  max %.2f | load-step dev median %.2f p95 %.2f  (%.0fs)' % (
        name, noise, ok.sum(), len(ok), np.median(iae), np.percentile(iae, 95), iae.max(), np.median(dev), np.percentile(dev, 95), time.time()-t0), flush=True)
