"""Independent parallel-mode validation experiment (constant line/load, APRBS excitation)."""
import numpy as np
from plant import Converter, P
from controllers import PIController
from nnlib import MLP
Rn = P['Rn']
def valid_run(seed=77, T=0.08, Vin=24.0, R=Rn*1.6):
    rng = np.random.default_rng(seed); c = Converter(Vin=Vin, R=R)
    pi = PIController(Kp=0.5, Ki=400.0); IL0 = 48**2/R/Vin
    c.x[:] = [IL0, 48]; c.ci[:] = [0, 1-Vin/48, 0, 0]; pi.reset(IL0)
    n = int(T/P['Tv']); out = np.zeros((n, 5)); vref = 48; d = 0; tr = td = 0; iL, vo = IL0, 48.0
    for k in range(n):
        if k >= tr: vref = rng.uniform(40, 56); tr = k + rng.integers(40, 150)
        if k >= td: d = rng.uniform(-2, 2); td = k + rng.integers(3, 25)
        u = float(np.clip(pi(vref, vo, iL, Vin) + d, 0, 15)); out[k] = [vo, iL, u, Vin, R]
        i_s, v_s, _ = c.step(u); iL, vo = i_s[-1], v_s[-1]
    return out
def free_run(m, ep, n=3):
    vo, iL, u, Vin = ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]
    vh = vo.copy(); ih = iL.copy()
    for k in range(n-1, len(ep)-1):
        X = np.array([[vh[k-j] for j in range(n)] + [ih[k-j] for j in range(n)] + [u[k-j] for j in range(n)] + [Vin[k]]])
        d = m(X)[0]; vh[k+1] = vh[k] + d[0]; ih[k+1] = max(ih[k] + d[1], 0)
    return vh, ih
fit = lambda y, yh: 100*(1 - np.linalg.norm(y-yh)/np.linalg.norm(y-y.mean()))
if __name__ == '__main__':
    ep = valid_run()
    res = {'ep': ep}
    for tag in ['sp_r3', 'par_r3']:
        m = MLP.load('../data/narx_%s.npz' % tag); vh, ih = free_run(m, ep)
        res[tag] = (vh, ih); print(tag, 'free-run FIT vo %.1f %%  iL %.1f %%  RMSE vo %.3f V' % (fit(ep[:, 0], vh), fit(ep[:, 1], ih), np.sqrt(np.mean((vh-ep[:, 0])**2))))
    np.save('../data/narx_valid.npy', res, allow_pickle=True)
