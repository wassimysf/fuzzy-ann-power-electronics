import numpy as np
from plant import Converter, P, N_OUT

def simulate(ctrl, T, events, Lf=1.0, Cf=1.0, Vin0=24.0, R0=None, Vref0=48.0,
             init='steady', noise=(0.0, 0.0), seed=0, settle=0.03):
    """events: list of (t, dict(Vin=..,R=..,Vref=..)) ; returns dict of 50 kHz logs.
    init='steady' pre-runs `settle` seconds at the initial point (not logged)."""
    R0 = P['Rn']*2 if R0 is None else R0
    c = Converter(Lf=Lf, Cf=Cf, Vin=Vin0, R=R0, noise=noise, seed=seed)
    vref = Vref0
    if init == 'steady':
        # start near steady state then let the controller settle
        IL0 = Vref0**2/R0/Vin0
        c.x[:] = [IL0, Vref0]; c.ci[:] = [0.0, 1-Vin0/Vref0, 0, 0]
        ctrl.reset(IL0)
        iL, vo = IL0, Vref0
        for k in range(int(settle/P['Tv'])):
            u = ctrl(vref, vo, iL, Vin0)
            i_s, v_s, d_s = c.step(u); iL, vo = i_s[-1], v_s[-1]
    else:
        ctrl.reset(0.0)
        i_s, v_s, d_s = c.step(0.0); iL, vo = i_s[-1], v_s[-1]
    nsteps = int(round(T/P['Tv']))
    ev = sorted(events, key=lambda z: z[0]); ei = 0
    log_v = np.empty(nsteps*N_OUT); log_i = np.empty(nsteps*N_OUT); log_d = np.empty(nsteps*N_OUT)
    log_u = np.empty(nsteps); log_ref = np.empty(nsteps*N_OUT); log_vin = np.empty(nsteps*N_OUT)
    for k in range(nsteps):
        t = k*P['Tv']
        while ei < len(ev) and ev[ei][0] <= t + 1e-12:
            d = ev[ei][1]
            if 'Vin' in d: c.Vin = d['Vin']
            if 'R' in d: c.R = d['R']
            if 'Vref' in d: vref = d['Vref']
            ei += 1
        u = ctrl(vref, vo, iL, c.Vin)
        i_s, v_s, d_s = c.step(u)
        sl = slice(k*N_OUT, (k+1)*N_OUT)
        log_v[sl] = c.vtrue;  log_i[sl] = i_s; log_d[sl] = d_s; log_ref[sl] = vref; log_vin[sl] = c.Vin
        log_u[k] = u
        iL, vo = i_s[-1], v_s[-1]
    t = np.arange(nsteps*N_OUT)*P['Ts']
    return dict(t=t, v=log_v, i=log_i, d=log_d, u=log_u, ref=log_ref, vin=log_vin,
                tu=np.arange(nsteps)*P['Tv'])

def metrics(r, t0, t1, band=0.01):
    """transient metrics for window [t0, t1)"""
    m = (r['t'] >= t0) & (r['t'] < t1)
    t = r['t'][m]-t0; v = r['v'][m]; ref = r['ref'][m]
    err = ref - v
    dev = np.max(np.abs(err))
    out = np.where(np.abs(err) > band*ref)[0]
    ts = t[out[-1]] if len(out) else 0.0
    iae = np.trapezoid(np.abs(err), t)
    itae = np.trapezoid(t*np.abs(err), t)
    return dict(dev=dev, ts=ts*1e3, iae=iae*1e3, itae=itae*1e6, ipk=np.max(r['i'][m]))
