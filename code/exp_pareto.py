"""Performance vs noise-sensitivity trade-off: PI gain sweep vs intelligent controllers."""
import numpy as np, pickle
from harness import simulate, metrics
from controllers import PIController
from ctrl_set import make
from exp_mc import cases
from plant import P
Rn = P['Rn']
def mc_iae(mk, n=150):
    out = []
    for j, c in enumerate(cases()[:n]):
        r = simulate(mk(), 0.065, [(0.005, dict(R=c['R1'])), (0.035, dict(Vin=c['Vin1']))], Lf=c['Lf'], Cf=c['Cf'], Vin0=c['Vin0'], R0=c['R0'])
        out.append(metrics(r, 0.005, 0.035)['iae'] + metrics(r, 0.035, 0.065)['iae'])
    return np.median(out), np.percentile(out, 95)
def noise_rms(mk):
    r = simulate(mk(), 0.05, [], R0=Rn, noise=(0.03, 0.02), seed=5)
    return np.std(r['u']), np.std(r['v'])
if __name__ == '__main__':
    pi0 = PIController(); res = {}
    for kap in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        mk = lambda: PIController(Kp=pi0.Kp*kap, Ki=pi0.Ki*kap)
        res[('PI', kap)] = mc_iae(mk) + noise_rms(mk); print('PI x%.2f' % kap, np.round(res[('PI', kap)], 3), flush=True)
    for name in ['PI-opt', 'FLC', 'ANN', 'NN-MPC']:
        n = 60 if name == 'NN-MPC' else 150
        res[(name, 1)] = mc_iae(lambda: make(name), n) + noise_rms(lambda: make(name)); print(name, np.round(res[(name, 1)], 3), flush=True)
    pickle.dump(res, open('../data/pareto.pkl', 'wb'))
