"""Parallel-mode (multi-step) fine-tuning of the NARX model with LM, using
forward sensitivity propagation (the 'sensitivity network' of Chapter 4)."""
import numpy as np, sys, time
from nnlib import MLP
from narx import regress, free_run, fit

def fwd_jacs(m, Xn, th=None):
    W1, b1, W2, b2 = m.unpack(th)
    B = Xn.shape[0]; nh, nin, nout = m.nh, m.nin, m.nout
    H = np.tanh(Xn @ W1.T + b1); dH = 1 - H**2
    Yn = H @ W2.T + b2
    Jt = np.zeros((B, nout, m.nparams))
    off_b1 = nh*nin; off_W2 = off_b1 + nh; off_b2 = off_W2 + nout*nh
    for o in range(nout):
        g = dH*W2[o]
        Jt[:, o, :nh*nin] = (g[:, :, None]*Xn[:, None, :]).reshape(B, -1)
        Jt[:, o, off_b1:off_W2] = g
        Jt[:, o, off_W2+o*nh:off_W2+(o+1)*nh] = H
        Jt[:, o, off_b2+o] = 1
    Jx = np.einsum('oh,bh,hi->boi', W2, dH, W1)   # B x nout x nin  (normalised)
    return Yn, Jt, Jx

def rollout(m, W, th=None, need_jac=True):
    """W: windows array B x (H+2) x 5 [vo,iL,u,Vin,R]; returns residuals (and Jacobian)"""
    B, L, _ = W.shape; Hh = L-2; P_ = m.nparams
    v = [W[:, 0, 0], W[:, 1, 0]]; i = [W[:, 0, 1], W[:, 1, 1]]
    Sv = [np.zeros((B, P_)), np.zeros((B, P_))]; Si = [np.zeros((B, P_)), np.zeros((B, P_))]
    res = []; jac = []
    sv, si = m.ys
    for k in range(1, L-1):
        X = np.column_stack([v[k], v[k-1], i[k], i[k-1], W[:, k, 2], W[:, k-1, 2], W[:, k, 3]])
        Xn = (X - m.xm)/m.xs
        Yn, Jt, Jx = fwd_jacs(m, Xn, th)
        vn = v[k] + sv*Yn[:, 0] + m.ym[0]; inn = i[k] + si*Yn[:, 1] + m.ym[1]
        v.append(vn); i.append(inn)
        if need_jac:
            dX = [Sv[k], Sv[k-1], Si[k], Si[k-1]]
            Svn = Sv[k] + sv*(Jt[:, 0] + sum((Jx[:, 0, j]/m.xs[j])[:, None]*dX[j] for j in range(4)))
            Sin = Si[k] + si*(Jt[:, 1] + sum((Jx[:, 1, j]/m.xs[j])[:, None]*dX[j] for j in range(4)))
            Sv.append(Svn); Si.append(Sin)
            jac += [Svn/1.0, Sin/4.0]
        res += [(vn - W[:, k+1, 0])/1.0, (inn - W[:, k+1, 1])/4.0]   # V and A weighted
    r = np.concatenate(res)
    return (r, np.vstack(jac)) if need_jac else r

def windows(eps, H, n, rng, const=False):
    out = []
    while len(out) < n:
        e = eps[rng.integers(len(eps))]; k = rng.integers(0, len(e)-H-2)
        w = e[k:k+H+2]
        if const and (np.ptp(w[:, 4]) > 0 or np.ptp(w[:, 3]) > 0): continue
        out.append(w)
    return np.array(out)

if __name__ == '__main__':
    nh = int(sys.argv[1]); H = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    D = np.load('../data/id_data.npy'); tr, va, te = D[:32], D[32:36], D[36:]
    m = MLP.load(sys.argv[4] if len(sys.argv) > 4 else '../data/narx_nh%d.npz' % nh)
    rng = np.random.default_rng(1)
    Wv = windows(va, H, 800, rng, const=True)
    mu = 1e-2; t0 = time.time(); best = (np.inf, m.theta.copy())
    NIT = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    for it in range(NIT):
        Wt = windows(tr, H, 1200, rng, const=True)                 # fresh mini-batch each epoch
        r, Jm = rollout(m, Wt)
        sse = r @ r; JTJ = Jm.T @ Jm; g = Jm.T @ r
        for _ in range(8):
            th = m.theta - np.linalg.solve(JTJ + mu*np.eye(m.nparams), g)
            rn = rollout(m, Wt, th, need_jac=False)
            if rn @ rn < sse: m.theta = th; mu = max(mu/5, 1e-6); break
            mu *= 8
        rv = rollout(m, Wv, need_jac=False); vv = rv @ rv / rv.size
        if vv < best[0]: best = (vv, m.theta.copy())
        if it % 10 == 0: print('it %2d  train %.4e  val %.4e  mu %.1e  %.0fs' % (it, sse/r.size, vv, mu, time.time()-t0), flush=True)
    m.theta = best[1]
    # evaluation
    rng2 = np.random.default_rng(7); Wte = windows(te, H, 2000, rng2, const=True)
    B = len(Wte); rr = rollout(m, Wte, need_jac=False).reshape(H, 2, B)
    print('H=%d-step RMSE on test: vo %.3f V (last step %.3f V)  iL %.3f A' % (H, np.sqrt((rr[:, 0]**2).mean()), np.sqrt((rr[-1, 0]**2).mean()), 4*np.sqrt((rr[:, 1]**2).mean())))
    fits = [(fit(e[:, 0], free_run(m, e)[0]), fit(e[:, 1], free_run(m, e)[1])) for e in te]
    print('free-run FIT %%: vo %.1f iL %.1f' % tuple(np.mean(fits, 0)))
    m.save('../data/narx_par_nh%d.npz' % nh)
