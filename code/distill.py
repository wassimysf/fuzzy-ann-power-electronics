"""DAgger imitation learning of the NN-MPC over randomised converters/scenarios."""
import numpy as np, time, json
from plant import Converter, P
from nnmpc import NNMPC
from policy import ANNPolicy, features, train_policy
from nnlib import MLP
Rn = P['Rn']
MPC_KW = dict(N=20, lam=0.2, gamma=0.1, decay=0.7)

def random_episode(rng, T=0.06):
    Lf, Cf = rng.uniform(0.7, 1.3, 2); Vin = rng.uniform(18, 30); R0 = Rn*rng.uniform(1, 4)
    ev = []; t = 0.004
    while t < T - 0.006:
        kind = rng.choice(['R', 'R', 'Vin', 'Vref'])
        if kind == 'R': ev.append((t, dict(R=Rn*rng.uniform(1, 4))))
        elif kind == 'Vin': ev.append((t, dict(Vin=rng.uniform(18, 30))))
        else: ev.append((t, dict(Vref=rng.uniform(44, 52))))
        t += rng.uniform(0.006, 0.015)
    startup = rng.random() < 0.2
    return dict(Lf=Lf, Cf=Cf, Vin=Vin, R0=R0, ev=ev, T=T, startup=startup)

def rollout(ep, teacher, student, beta, rng, seed):
    c = Converter(Lf=ep['Lf'], Cf=ep['Cf'], Vin=ep['Vin'], R=ep['R0'], seed=seed)
    vref = 48.0
    if ep['startup']:
        iL, vo = 0.0, ep['Vin'] - 0.6; u0 = 0.0
    else:
        IL0 = 48**2/ep['R0']/ep['Vin']; c.x[:] = [IL0, 48.0]; c.ci[:] = [0, 1 - ep['Vin']/48, 0, 0]
        iL, vo, u0 = IL0, 48.0, IL0
    teacher.reset(u0); student.reset(u0)
    X, Y = [], []
    n = int(ep['T']/P['Tv']); ev = sorted(ep['ev'], key=lambda z: z[0]); ei = 0
    for k in range(n):
        t = k*P['Tv']
        while ei < len(ev) and ev[ei][0] <= t:
            d = ev[ei][1]
            if 'Vin' in d: c.Vin = d['Vin']
            if 'R' in d: c.R = d['R']
            if 'Vref' in d: vref = d['Vref']
            ei += 1
        hs = dict(student.h); hs['i1'] = iL if hs['i1'] is None else hs['i1']
        x = features(vref, vo, iL, c.Vin, hs)
        ut = teacher(vref, vo, iL, c.Vin)                # teacher label (teacher keeps its own state)
        us = student(vref, vo, iL, c.Vin)
        X.append(x); Y.append(ut - hs['u1'])            # target increment relative to applied u(k-1)
        u = ut if rng.random() < beta else us
        student.h['u1'] = u                              # applied action
        teacher.hu[0] = u; teacher.u_prev = u
        i_s, v_s, _ = c.step(u); iL, vo = i_s[-1], v_s[-1]
    return np.array(X), np.array(Y)

if __name__ == '__main__':
    rng = np.random.default_rng(11); t0 = time.time()
    teacher = NNMPC(**MPC_KW); student = ANNPolicy(nh=10)
    DX, DY = [], []
    for it, (neps, beta) in enumerate([(70, 1.0), (50, 0.5), (50, 0.2), (40, 0.0)]):
        for e in range(neps):
            ep = random_episode(rng)
            X, Y = rollout(ep, teacher, student, beta if it else 1.0, rng, seed=int(rng.integers(1e6)))
            DX.append(X); DY.append(Y)
        Xa = np.concatenate(DX); Ya = np.concatenate(DY)
        idx = rng.permutation(len(Xa)); ntr = int(0.85*len(Xa))
        if it == 0: student.net.fit_norm(Xa, Ya[:, None])
        mt, mv = train_policy(student.net, Xa[idx[:ntr]], Ya[idx[:ntr]], Xa[idx[ntr:]], Ya[idx[ntr:]])
        print('DAgger iter %d: %d samples  mse_tr %.4f  mse_val %.4f  (%.0fs)' % (it, len(Xa), mt, mv, time.time()-t0), flush=True)
        student.net.save('../data/policy.npz')
