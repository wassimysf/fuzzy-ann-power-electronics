"""Small-signal design of the outer PI voltage loop (worst-case corner)."""
import numpy as np
from plant import P, KP_I, KI_I, N_OUT

def Gvi(s, Vin, R, Lf=1.0, Cf=1.0, V=P['Vref']):
    L = P['L']*Lf; C = P['C']*Cf
    D = 1 - Vin/V
    IL = V/((1-D)*R)
    wz = (1-D)**2*R/L
    return (1-D)*R/2*(1 - s/wz)/(1 + s*R*C/2), wz

def Gci(s, V=P['Vref'], Lf=1.0):
    # inner loop: PI * V/(sL) * delay(1.5 Ts) closed
    L = P['L']*Lf; Ts = P['Ts']
    Ci = KP_I + KI_I/s
    G = V/(s*L)*np.exp(-1.5*Ts*s)
    T = Ci*G
    return T/(1+T)

def loop(s, Kp, Ki, Vin, R, Lf=1, Cf=1):
    Tv = P['Tv']
    Cv = Kp + Ki/s
    g, wz = Gvi(s, Vin, R, Lf, Cf)
    return Cv*Gci(s, Lf=Lf)*g*np.exp(-0.5*Tv*s), wz

def margins(Kp, Ki, Vin, R, Lf=1, Cf=1):
    f = np.logspace(0, 4.3, 20000); s = 2j*np.pi*f
    Lj, wz = loop(s, Kp, Ki, Vin, R, Lf, Cf)
    mag = np.abs(Lj); ph = np.unwrap(np.angle(Lj))*180/np.pi
    i = np.where(mag < 1)[0][0]
    fc = f[i]; pm = 180 + ph[i]
    j = np.where(ph < -180)[0]
    gm = -20*np.log10(mag[j[0]]) if len(j) else np.inf
    return fc, pm, gm, wz/2/np.pi

def design(fc, pm_target, Vin, R, Lf, Cf):
    w = 2*np.pi*fc; s = 1j*w
    # PI zero placed to give target phase margin
    G, _ = loop(s, 1.0, 0.0, Vin, R, Lf, Cf)   # Kp=1, no integral
    phG = np.angle(G, deg=True)
    # PI phase = -atan(wz/w); need 180 + phG - atan = pm
    lag = 180 + phG - pm_target
    wzpi = w*np.tan(np.radians(max(lag, 1.0)))
    Kp = 1/np.abs(G*(1+wzpi/s))
    return Kp, Kp*wzpi

if __name__ == '__main__':
    # worst case: Vin=18 V, full load, L +30 % (lowest RHP zero), C -30 %
    wc = dict(Vin=18.0, R=P['Rn'], Lf=1.3, Cf=0.7)
    Kp, Ki = design(180.0, 55.0, **wc)
    print('PI: Kp=%.4f A/V  Ki=%.2f A/(V s)' % (Kp, Ki))
    for Vin in (18, 24, 30):
        for R in (P['Rn'], 2*P['Rn'], 4*P['Rn']):
            for Lf, Cf in ((1, 1), (1.3, 0.7), (0.7, 1.3)):
                fc, pm, gm, fz = margins(Kp, Ki, Vin, R, Lf, Cf)
                print('Vin=%2d R=%5.2f L=%.1f C=%.1f | fc=%6.1f Hz PM=%5.1f deg GM=%5.1f dB  f_RHPZ=%6.0f Hz' % (Vin, R, Lf, Cf, fc, pm, gm, fz))
    np.save('../data/pi_gains.npy', np.array([Kp, Ki]))
