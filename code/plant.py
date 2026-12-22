"""
Switched (cycle-by-cycle) model of a 24->48 V / 200 W DC-DC boost converter
with parasitics, centre-aligned PWM, synchronous sampling, one-period
computational delay and an inner average-current-mode PI loop.
All outer (voltage) controllers share this exact plant + inner loop.
"""
import numpy as np
from numba import njit

# ---------------- nominal parameters ----------------
P = dict(
    Vin=24.0, Vref=48.0, Pn=200.0,
    L=220e-6, rL=40e-3, C=470e-6, rC=20e-3,
    Ron=15e-3, VF=0.6, rD=20e-3,
    fs=50e3, Imax=15.0,
)
P['Rn'] = P['Vref']**2 / P['Pn']          # 11.52 ohm (full load)
P['Ts'] = 1.0 / P['fs']
N_OUT = 5                                  # outer loop runs every 5 PWM periods (10 kHz)
P['Tv'] = N_OUT * P['Ts']

# inner current-loop PI (designed for fci ~ 2.5 kHz, see report Sec. IV-A)
KP_I = 2*np.pi*2500*P['L']/P['Vref']       # ~0.072 1/A
KI_I = KP_I*2*np.pi*500                    # ~226 1/(A s)


@njit(cache=True)
def _deriv(iL, vC, on, Vin, R, L, rL, C, rC, Ron, VF, rD):
    # returns diL, dvC, vo ; handles DCM (diode blocks negative current)
    if on:
        vo = vC * R / (R + rC)
        diL = (Vin - iL * (rL + Ron)) / L
        dvC = -vo / (R * C)
    else:
        if iL > 0.0:
            vo = (vC + rC * iL) * R / (R + rC)
            diL = (Vin - iL * (rL + rD) - VF - vo) / L
            dvC = (iL - vo / R) / C
        else:
            vo = vC * R / (R + rC)
            vx = Vin - VF - vo
            if vx > 0.0:          # diode would conduct again
                diL = vx / L
            else:
                diL = 0.0
            dvC = -vo / (R * C)
    return diL, dvC, vo


@njit(cache=True)
def _integrate(iL, vC, on, T, nsub, Vin, R, L, rL, C, rC, Ron, VF, rD):
    if T <= 0.0:
        return iL, vC
    h = T / nsub
    for _ in range(nsub):
        k1i, k1v, _v = _deriv(iL, vC, on, Vin, R, L, rL, C, rC, Ron, VF, rD)
        i2 = iL + h * k1i
        v2 = vC + h * k1v
        if (not on) and i2 < 0.0:
            i2 = 0.0
        k2i, k2v, _v = _deriv(i2, v2, on, Vin, R, L, rL, C, rC, Ron, VF, rD)
        iL = iL + 0.5 * h * (k1i + k2i)
        vC = vC + 0.5 * h * (k1v + k2v)
        if (not on) and iL < 0.0:
            iL = 0.0
    return iL, vC


@njit(cache=True)
def vout(iL, vC, R, rC, on):
    if on or iL <= 0.0:
        return vC * R / (R + rC)
    return (vC + rC * iL) * R / (R + rC)


@njit(cache=True)
def run_inner(x, ci, iref, Vin, R, Lr, Cr, rL, rC, Ron, VF, rD, Ts, kp, ki,
              nper, nsub, noise_i, noise_v, rnd):
    """
    Simulate `nper` PWM periods with inner current PI at fs.
    x  = [iL, vC]                 plant state (modified in place)
    ci = [integ, d_next, iL_s, vo_s]  inner-loop state (modified in place)
    Returns arrays (iL_sample, vo_sample, duty) of length nper sampled at the
    start of each period (= middle of OFF interval with centre-aligned PWM
    -> average inductor current in CCM).
    """
    iLs = np.empty(nper)
    vos = np.empty(nper)
    ds = np.empty(nper)
    vtrue = np.empty(nper)
    for k in range(nper):
        iL = x[0]; vC = x[1]
        # ---- synchronous sampling (with optional sensor noise) ----
        i_meas = iL + noise_i * rnd[2 * k]
        v_meas = vout(iL, vC, R, rC, False) + noise_v * rnd[2 * k + 1]
        iLs[k] = i_meas; vos[k] = v_meas; vtrue[k] = vout(iL, vC, R, rC, False)
        # ---- apply duty computed in previous period (1-period delay) ----
        d = ci[1]
        ds[k] = d
        # ---- compute next duty: PI + input/output feedforward ----
        e = iref - i_meas
        integ = ci[0] + ki * Ts * e
        vden = v_meas if v_meas > 1.0 else 1.0
        dff = 1.0 - Vin / vden
        dn = dff + kp * e + integ
        # anti-windup (conditional integration) + duty limits
        if dn > 0.95:
            dn = 0.95
            if e < 0: ci[0] = integ
        elif dn < 0.0:
            dn = 0.0
            if e > 0: ci[0] = integ
        else:
            ci[0] = integ
        ci[1] = dn
        # ---- centre-aligned PWM: OFF (1-d)/2, ON d, OFF (1-d)/2 ----
        toff = 0.5 * (1.0 - d) * Ts
        ton = d * Ts
        iL, vC = _integrate(iL, vC, False, toff, nsub, Vin, R, Lr, rL, Cr, rC, Ron, VF, rD)
        iL, vC = _integrate(iL, vC, True, ton, nsub, Vin, R, Lr, rL, Cr, rC, Ron, VF, rD)
        iL, vC = _integrate(iL, vC, False, toff, nsub, Vin, R, Lr, rL, Cr, rC, Ron, VF, rD)
        x[0] = iL; x[1] = vC
    return iLs, vos, ds, vtrue


@njit(cache=True)
def run_waveform(x, d, Vin, R, Lr, Cr, rL, rC, Ron, VF, rD, Ts, nper, npts):
    """fine-resolution waveform at fixed duty (for ripple figure)"""
    out_t = np.empty(nper * 3 * npts); out_i = np.empty(nper * 3 * npts); out_v = np.empty(nper * 3 * npts)
    t = 0.0; m = 0
    iL = x[0]; vC = x[1]
    for k in range(nper):
        segs = ((False, 0.5 * (1 - d) * Ts), (True, d * Ts), (False, 0.5 * (1 - d) * Ts))
        for s in range(3):
            on = segs[s][0]; T = segs[s][1]
            h = T / npts
            for j in range(npts):
                iL, vC = _integrate(iL, vC, on, h, 4, Vin, R, Lr, rL, Cr, rC, Ron, VF, rD)
                t += h
                out_t[m] = t; out_i[m] = iL; out_v[m] = vout(iL, vC, R, rC, on); m += 1
    return out_t, out_i, out_v


class Converter:
    """Python wrapper: one outer-loop step = N_OUT PWM periods."""
    def __init__(self, Lf=1.0, Cf=1.0, Vin=None, R=None, noise=(0.0, 0.0), seed=0, nsub=8, x0=None):
        p = P
        self.L = p['L'] * Lf; self.C = p['C'] * Cf
        self.Vin = p['Vin'] if Vin is None else Vin
        self.R = p['Rn'] if R is None else R
        Vi = self.Vin
        self.x = np.array([0.0, Vi - p['VF']]) if x0 is None else np.array(x0, float)
        self.ci = np.array([0.0, 0.0, 0.0, 0.0])
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.nsub = nsub
        self.kp, self.ki = KP_I, KI_I

    def step(self, iref):
        p = P
        rnd = self.rng.standard_normal(2 * N_OUT)
        iLs, vos, ds, vt = run_inner(self.x, self.ci, float(iref), self.Vin, self.R, self.L, self.C,
                                 p['rL'], p['rC'], p['Ron'], p['VF'], p['rD'], p['Ts'],
                                 self.kp, self.ki, N_OUT, self.nsub,
                                 self.noise[0], self.noise[1], rnd)
        self.vtrue = vt
        return iLs, vos, ds
