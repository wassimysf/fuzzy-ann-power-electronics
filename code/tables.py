import pickle, numpy as np, json
B = pickle.load(open('../data/bench.pkl', 'rb'))
names = ['PI', 'PI-opt', 'FLC', 'NN-MPC', 'ANN']
lab = {'PI': 'PI (robust)', 'PI-opt': 'PI (sim.-opt.)', 'FLC': 'Fuzzy (Mamdani)', 'NN-MPC': 'NN-MPC', 'ANN': 'ANN policy'}
S = {}
print('% Table: benchmark transients  dev[V] / ts[ms] / IAE[V ms]')
for n in names:
    cells = []
    for tn in ['load', 'line', 'corner']:
        for m in B[(n, tn)]['m']:
            cells.append('%.2f/%.2f/%.1f' % (m['dev'], m['ts'], m['iae']))
    S[n] = {tn: B[(n, tn)]['m'] for tn in ['load', 'line', 'corner', 'startup']}
    print(lab[n], '&', ' & '.join(cells), r'\\')
print('% startup ramp: track err, os, ts after ramp, IAE')
for n in names:
    m = B[(n, 'startup')]['m'][0]; print(n, 'track %.2f os %.2f ts %.2f IAE %.1f' % (m['track'], m['os'], m['tr'], m['iae']))
print('% Monte Carlo')
MC = {}
for n in names:
    row = []
    for suf in ['', '_noise']:
        try: res = pickle.load(open('../data/mc_%s%s.pkl' % (n, suf), 'rb'))
        except Exception: row.append(None); continue
        iae = np.array([x['m1']['iae'] + x['m2']['iae'] for x in res]); dev = np.array([max(x['m1']['dev'], x['m2']['dev']) for x in res])
        ok = sum(x['ok'] for x in res)
        row.append(dict(ok=int(ok), med=float(np.median(iae)), p95=float(np.percentile(iae, 95)), mx=float(iae.max()), dev95=float(np.percentile(dev, 95)), devmed=float(np.median(dev))))
    MC[n] = row
    print(n, row)
par = pickle.load(open('../data/pareto.pkl', 'rb'))
print('% noise jitter iref rms (A):', {n: round(par[(n, 1)][2], 3) for n in ['PI-opt', 'FLC', 'NN-MPC', 'ANN']}, 'PI', round(par[('PI', 1.0)][2], 3))
json.dump(dict(MC=MC), open('../data/summary.json', 'w'), indent=1)
