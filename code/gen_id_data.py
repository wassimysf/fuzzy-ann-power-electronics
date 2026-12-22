"""Closed-loop identification experiment on the switched converter (nominal L, C):
APRBS reference + APRBS current dither + random line/load profile."""
import numpy as np
from plant import Converter, P
from controllers import PIController
Rn = P['Rn']
def episode(seed, T=0.25, rand_lc=False):
    rng = np.random.default_rng(seed)
    Vin = rng.uniform(17, 31); R = Rn*rng.uniform(0.9, 4.5)
    Lf, Cf = (rng.uniform(0.65, 1.35), rng.uniform(0.65, 1.35)) if rand_lc else (1.0, 1.0)
    c = Converter(Vin=Vin, R=R, seed=seed, Lf=Lf, Cf=Cf)
    pi = PIController(Kp=0.5, Ki=400.0)   # deliberately soft loop -> rich excitation
    IL0 = 48**2/R/Vin; c.x[:] = [IL0, 48.0]; c.ci[:] = [0, 1-Vin/48, 0, 0]; pi.reset(IL0)
    n = int(T/P['Tv']); out = np.zeros((n, 5))   # vo, iL, u, Vin, R
    vref = 48.0; dither = 0.0; t_ref = t_dith = t_vin = t_R = 0
    iL, vo = IL0, 48.0
    for k in range(n):
        if k >= t_ref: vref = rng.uniform(max(Vin+4, 30), 58); t_ref = k + rng.integers(30, 150)
        if k >= t_dith: dither = rng.uniform(-2.5, 2.5); t_dith = k + rng.integers(2, 25)
        if k >= t_vin: c.Vin = Vin = rng.uniform(17, 31); t_vin = k + rng.integers(200, 700)
        if k >= t_R: c.R = R = Rn*rng.uniform(0.9, 4.5); t_R = k + rng.integers(100, 500)
        u = float(np.clip(pi(vref, vo, iL, Vin) + dither, 0, P['Imax']))
        out[k] = [vo, iL, u, Vin, R]
        i_s, v_s, _ = c.step(u); iL, vo = i_s[-1], v_s[-1]
    return out
if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'rand':
        eps = [episode(1000+s, rand_lc=True) for s in range(80)]
        np.save('../data/id_data_rand.npy', np.array(eps))
    else:
        eps = [episode(s) for s in range(40)]
        np.save('../data/id_data.npy', np.array(eps))
    a = np.concatenate(eps)
    print('samples', a.shape, 'vo range %.1f-%.1f  iL %.1f-%.1f  u %.1f-%.1f' % (a[:,0].min(), a[:,0].max(), a[:,1].min(), a[:,1].max(), a[:,2].min(), a[:,2].max()))
