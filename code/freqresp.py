"""Simulated network analyser: small-signal iref->vo response of the switched model vs averaged model."""
import numpy as np, sys
from plant import Converter, P, N_OUT
from design_pi import Gvi, Gci
def measure(f, Vin=24.0, R=None, Lf=1.0, Cf=1.0, amp=0.15):
    R = P['Rn'] if R is None else R
    c = Converter(Vin=Vin, R=R, Lf=Lf, Cf=Cf)
    IL0 = 48**2/R/Vin*1.04
    c.x[:] = [IL0, 48]; c.ci[:] = [0, 1-Vin/48, 0, 0]
    for _ in range(int(0.02/P['Tv'])): c.step(IL0)          # settle
    nper = max(4, int(np.ceil(4*f*0.02)))                    # >= 4 periods
    T = nper/f; n = int(round(T/P['Tv']))
    u = np.zeros(n); v = np.zeros(n)
    for k in range(n):
        t = k*P['Tv']; u[k] = IL0 + amp*np.sin(2*np.pi*f*t)
        i_s, v_s, _ = c.step(u[k]); v[k] = v_s.mean()
    t = np.arange(n)*P['Tv']; w = np.exp(-2j*np.pi*f*t)
    U = (u*w).sum(); V = ((v - v.mean())*w).sum()
    return V/U
if __name__ == '__main__':
    fs = np.array([10, 20, 40, 70, 100, 150, 250, 400, 600, 1000, 1500, 2500])
    out = {}
    for tag, kw in [('nom', dict(Vin=24.0)), ('worst', dict(Vin=18.0, Lf=1.3, Cf=0.7))]:
        H = np.array([measure(f, **kw) for f in fs])
        s = 2j*np.pi*fs
        Lf = kw.get('Lf', 1.0); Cf = kw.get('Cf', 1.0)
        G = Gci(s, Lf=Lf)*Gvi(s, kw['Vin'], P['Rn'], Lf, Cf)[0]
        out[tag] = (fs, H, G)
        for f, h, g in zip(fs, H, G):
            print('%s f=%5d  sim |H|=%6.2f dB ph=%7.1f | model %6.2f dB ph=%7.1f' % (tag, f, 20*np.log10(abs(h)), np.angle(h, deg=True), 20*np.log10(abs(g)), np.angle(g, deg=True)))
    np.save('../data/freqresp.npy', out, allow_pickle=True)
