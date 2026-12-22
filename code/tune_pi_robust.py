import numpy as np, itertools
from design_pi import margins
from plant import P
corners = [(V, R, Lf, Cf) for V in (18, 24, 30) for R in (P['Rn'], 2*P['Rn'], 4*P['Rn'])
           for Lf in (0.7, 1.0, 1.3) for Cf in (0.7, 1.0, 1.3)]
best = None
for Kp in np.linspace(0.3, 1.6, 27):
    for wz in np.linspace(100, 2000, 39):
        Ki = Kp*wz
        res = [margins(Kp, Ki, *c) for c in corners]
        pm = min(r[1] for r in res); gm = min(r[2] for r in res); fcmin = min(r[0] for r in res)
        if pm >= 45 and gm >= 10:
            score = fcmin
            if best is None or score > best[0]:
                best = (score, Kp, Ki, pm, gm, max(r[0] for r in res))
print('robust PI: fc_min=%.1f Hz Kp=%.4f Ki=%.1f  PMmin=%.1f GMmin=%.1f fc_max=%.1f' % best)
np.save('../data/pi_gains.npy', np.array([best[1], best[2]]))
