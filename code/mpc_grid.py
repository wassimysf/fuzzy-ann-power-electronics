import numpy as np, itertools, sys
from nnmpc import NNMPC
from harness import simulate, metrics
from tune import SCEN
def evalc(c, scen=(1,)):
    out = []; tot = 0
    for s in scen:
        Vin0, Lf, Cf, ev = SCEN[s]; R0 = 2*11.52 if 'R' in ev[0][1] else 11.52
        r = simulate(c, 0.065, ev, Lf=Lf, Cf=Cf, Vin0=Vin0, R0=R0)
        m1 = metrics(r, 0.005, 0.035); m2 = metrics(r, 0.035, 0.065); osc = np.ptp(r['v'][-1000:])
        tot += m1['iae'] + m2['iae'] + 200*max(0, osc-0.25); out.append('%.1f/%.1f(%.2f)' % (m1['iae'], m2['iae'], osc))
    return tot, ' | '.join(out)
if __name__ == '__main__':
    model = sys.argv[1]; nlag = int(sys.argv[2])
    for N, lam, gamma, dm in itertools.product((20, 35), (0.05, 0.2), (0.1, 0.3), (1.0, 0.85)):
        c = NNMPC(model=model, nlag=nlag, N=N, lam=lam, gamma=gamma, decay=dm)
        tot, s = evalc(c, (1,))
        print('N=%d lam=%.2f g=%.1f decay=%.2f  J2=%.1f  %s' % (N, lam, gamma, dm, tot, s), flush=True)
