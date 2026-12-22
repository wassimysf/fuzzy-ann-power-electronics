"""Generic-lag NARX: x(k) = [vo(k..k-n+1), iL(k..k-n+1), u(k..k-n+1), Vin(k)] -> [dvo, diL]
   Stage 1: series-parallel LM;  Stage 2: parallel-mode LM with forward sensitivities."""
import numpy as np, sys, time
from nnlib import MLP
from narx_parallel import fwd_jacs

def regress(ep, n):
    vo, iL, u, Vin = ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]
    k = np.arange(n-1, len(ep)-1)
    X = np.column_stack([vo[k-j] for j in range(n)] + [iL[k-j] for j in range(n)] + [u[k-j] for j in range(n)] + [Vin[k]])
    Y = np.column_stack([vo[k+1]-vo[k], iL[k+1]-iL[k]])
    return X, Y

def windows(eps, H, nwin, n, rng, const=True):
    out = []
    while len(out) < nwin:
        e = eps[rng.integers(len(eps))]; k = rng.integers(n-1, len(e)-H-1)
        w = e[k-n+1:k+H+1]
        if const and (np.ptp(w[:, 4]) > 0 or np.ptp(w[:, 3]) > 0): continue
        out.append(w)
    return np.array(out)

def rollout(m, W, n, th=None, need_jac=True):
    B, Ltot, _ = W.shape; H = Ltot - n; P_ = m.nparams
    v = [W[:, j, 0] for j in range(n)]; i = [W[:, j, 1] for j in range(n)]
    Sv = [np.zeros((B, P_)) for _ in range(n)]; Si = [np.zeros((B, P_)) for _ in range(n)]
    sv, si = m.ys; res = []; jac = []
    for k in range(n-1, Ltot-1):
        X = np.column_stack([v[k-j] for j in range(n)] + [i[k-j] for j in range(n)] + [W[:, k-j, 2] for j in range(n)] + [W[:, k, 3]])
        Xn = (X - m.xm)/m.xs
        Yn, Jt, Jx = fwd_jacs(m, Xn, th)
        vn = v[k] + sv*Yn[:, 0] + m.ym[0]; inn = i[k] + si*Yn[:, 1] + m.ym[1]
        v.append(vn); i.append(inn)
        if need_jac:
            dX = [Sv[k-j] for j in range(n)] + [Si[k-j] for j in range(n)]
            Svn = Sv[k] + sv*(Jt[:, 0] + sum((Jx[:, 0, j]/m.xs[j])[:, None]*dX[j] for j in range(2*n)))
            Sin = Si[k] + si*(Jt[:, 1] + sum((Jx[:, 1, j]/m.xs[j])[:, None]*dX[j] for j in range(2*n)))
            Sv.append(Svn); Si.append(Sin); jac += [Svn, Sin/4.0]
        res += [vn - W[:, k+1, 0], (inn - W[:, k+1, 1])/4.0]
    r = np.concatenate(res)
    return (r, np.vstack(jac)) if need_jac else r

def train_parallel(m, tr, va, n, H, NIT, rng, nb=1200, verbose=True):
    Wv = windows(va, H, 800, n, rng); mu = 1e-2; best = (np.inf, m.theta.copy()); t0 = time.time()
    for it in range(NIT):
        Wt = windows(tr, H, nb, n, rng)
        r, Jm = rollout(m, Wt, n); sse = r @ r; JTJ = Jm.T @ Jm; g = Jm.T @ r
        for _ in range(8):
            th = m.theta - np.linalg.solve(JTJ + mu*np.eye(m.nparams), g)
            rn = rollout(m, Wt, n, th, need_jac=False)
            if rn @ rn < sse: m.theta = th; mu = max(mu/5, 1e-6); break
            mu *= 8
        rv = rollout(m, Wv, n, need_jac=False); vv = rv @ rv/rv.size
        if vv < best[0]: best = (vv, m.theta.copy())
        if verbose and it % 20 == 0: print('   par it %3d H=%d train %.3e val %.3e mu %.1e %.0fs' % (it, H, sse/r.size, vv, mu, time.time()-t0), flush=True)
    m.theta = best[1]

def horizon_rmse(m, te, n, H, rng):
    W = windows(te, H, 2000, n, rng); B = len(W)
    rr = rollout(m, W, n, need_jac=False).reshape(H, 2, B)
    return np.sqrt((rr[:, 0]**2).mean(1)), 4*np.sqrt((rr[:, 1]**2).mean(1))

if __name__ == '__main__':
    data, n, nh, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    D = np.load(data); nE = len(D); tr, va, te = D[:int(.8*nE)], D[int(.8*nE):int(.9*nE)], D[int(.9*nE):]
    X, Y = map(np.concatenate, zip(*[regress(e, n) for e in tr])); Xv, Yv = map(np.concatenate, zip(*[regress(e, n) for e in va]))
    rng = np.random.default_rng(0); idx = rng.choice(len(X), 30000, replace=False)
    m = MLP(X.shape[1], nh, 2, seed=3); m.fit_norm(X, Y)
    m.train_lm(X[idx], Y[idx], Xv[::3], Yv[::3], epochs=150, patience=10, verbose=False)
    m.save('../data/narx_sp_%s.npz' % tag)
    e_sp = horizon_rmse(m, te, n, 25, np.random.default_rng(7))
    print('series-parallel: 1-step %.4f V, 25-step %.3f V' % (e_sp[0][0], e_sp[0][-1]), flush=True)
    train_parallel(m, tr, va, n, 10, 40, rng)
    train_parallel(m, tr, va, n, 25, 100, rng)
    e_p = horizon_rmse(m, te, n, 25, np.random.default_rng(7))
    print('parallel: 1-step %.4f V, 10-step %.3f V, 25-step %.3f V ; iL 25-step %.3f A' % (e_p[0][0], e_p[0][9], e_p[0][-1], e_p[1][-1]))
    np.save('../data/narx_hor_%s.npy' % tag, np.array([e_sp[0], e_p[0], e_sp[1], e_p[1]]))
    m.save('../data/narx_par_%s.npz' % tag)
