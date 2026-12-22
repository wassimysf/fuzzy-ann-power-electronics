import numpy as np, pickle, time
from harness import simulate, metrics
from ctrl_set import make
from plant import P
Rn = P['Rn']
TESTS = {
  'startup': dict(T=0.03, ev=[(k*1e-4, dict(Vref=min(48.0, 23.4 + (48-23.4)*k*1e-4/0.01))) for k in range(101)], init='cold', R0=2*Rn),
  'load':    dict(T=0.06, ev=[(0.005, dict(R=Rn)), (0.035, dict(R=4*Rn))], R0=2*Rn),
  'line':    dict(T=0.06, ev=[(0.005, dict(Vin=18.0)), (0.035, dict(Vin=30.0))], R0=Rn),
  'corner':  dict(T=0.06, ev=[(0.005, dict(R=Rn)), (0.035, dict(R=4*Rn))], R0=2*Rn, Vin0=18.0, Lf=1.3, Cf=0.7),
}
if __name__ == '__main__':
    out = {}
    for name in ['PI', 'PI-opt', 'FLC', 'NN-MPC', 'ANN']:
        for tn, tc in TESTS.items():
            c = make(name)
            r = simulate(c, tc['T'], tc['ev'], R0=tc['R0'], Vin0=tc.get('Vin0', 24.0), Lf=tc.get('Lf', 1.0), Cf=tc.get('Cf', 1.0),
                         init=tc.get('init', 'steady'))
            if tn == 'startup':
                m = [metrics(r, 0.0, 0.03)]
                v = r['v']; m[0]['os'] = max(0, v.max() - 48)
                m[0]['track'] = np.max(np.abs(r['ref'] - v)[r['t'] < 0.01])        # ramp-tracking error
                k = np.where((r['t'] > 0.01) & (np.abs(v - 48) > 0.48))[0]; m[0]['tr'] = (r['t'][k[-1]] - 0.01)*1e3 if len(k) else 0.0
            else:
                m = [metrics(r, 0.005, 0.035), metrics(r, 0.035, 0.06)]
            out[(name, tn)] = dict(r=r, m=m)
            print(name, tn, ' | '.join('dev %.2f V ts %.2f ms IAE %.2f' % (x['dev'], x['ts'], x['iae']) + (' os %.2f ts_after_ramp %.2f track %.2f' % (x['os'], x['tr'], x['track']) if 'os' in x else '') for x in m), flush=True)
    pickle.dump(out, open('../data/bench.pkl', 'wb'))
