"""NARX (series-parallel) neural identification of the converter + parallel-mode validation."""
import numpy as np, sys
from nnlib import MLP
NA = 2  # output lags (vo, iL);  NB = 2 input lags (u)

def regress(ep):
    vo, iL, u, Vin = ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]
    k = np.arange(1, len(ep)-1)
    X = np.column_stack([vo[k], vo[k-1], iL[k], iL[k-1], u[k], u[k-1], Vin[k]])
    Y = np.column_stack([vo[k+1]-vo[k], iL[k+1]-iL[k]])
    return X, Y

def free_run(model, ep, k0=1):
    """parallel (closed-loop) simulation: model fed with its own past outputs"""
    vo, iL, u, Vin = ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]
    n = len(ep); vh = np.zeros(n); ih = np.zeros(n)
    vh[:k0+1] = vo[:k0+1]; ih[:k0+1] = iL[:k0+1]
    for k in range(k0, n-1):
        x = np.array([[vh[k], vh[k-1], ih[k], ih[k-1], u[k], u[k-1], Vin[k]]])
        d = model(x)[0]; vh[k+1] = vh[k] + d[0]; ih[k+1] = max(ih[k] + d[1], 0.0)
    return vh, ih

def fit(y, yh): return 100*(1 - np.linalg.norm(y-yh)/np.linalg.norm(y-y.mean()))

if __name__ == '__main__':
    D = np.load('../data/id_data.npy')
    tr, va, te = D[:32], D[32:36], D[36:]
    X, Y = map(np.concatenate, zip(*[regress(e) for e in tr]))
    Xv, Yv = map(np.concatenate, zip(*[regress(e) for e in va]))
    rng = np.random.default_rng(0); idx = rng.choice(len(X), 30000, replace=False)
    nh = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    m = MLP(7, nh, 2, seed=3); m.fit_norm(X, Y)
    hist = m.train_lm(X[idx], Y[idx], Xv[::3], Yv[::3], epochs=150, patience=10, verbose=True)
    np.save('../data/narx_hist.npy', hist)
    # one-step-ahead (series-parallel) error on test set
    Xt, Yt = map(np.concatenate, zip(*[regress(e) for e in te]))
    P_ = m(Xt); rm = np.sqrt(((P_-Yt)**2).mean(0))
    print('nh=%d params=%d  one-step RMSE: vo %.4f V  iL %.4f A' % (nh, m.nparams, rm[0], rm[1]))
    fits = []
    for e in te:
        vh, ih = free_run(m, e); fits.append((fit(e[:, 0], vh), fit(e[:, 1], ih)))
    print('parallel-mode (free-run) FIT %%: vo %.1f  iL %.1f' % tuple(np.mean(fits, 0)))
    m.save('../data/narx_nh%d.npz' % nh)
