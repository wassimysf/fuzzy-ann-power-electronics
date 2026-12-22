"""Minimal MLP (1 tanh hidden layer, linear outputs) trained with the
Levenberg-Marquardt algorithm (Hagan & Menhaj, 1994) -- no external DL library."""
import numpy as np

class MLP:
    def __init__(self, nin, nh, nout, seed=0):
        rng = np.random.default_rng(seed)
        self.nin, self.nh, self.nout = nin, nh, nout
        # Nguyen-Widrow-like init
        W1 = rng.uniform(-1, 1, (nh, nin)) * 0.7 * nh**(1/nin) / np.sqrt(nin)
        b1 = rng.uniform(-1, 1, nh) * 0.5
        W2 = rng.normal(0, 0.1, (nout, nh)); b2 = np.zeros(nout)
        self.theta = np.concatenate([W1.ravel(), b1, W2.ravel(), b2])
        self.xm = np.zeros(nin); self.xs = np.ones(nin); self.ym = np.zeros(nout); self.ys = np.ones(nout)
    def unpack(self, th=None):
        th = self.theta if th is None else th
        i = 0; nh, nin, nout = self.nh, self.nin, self.nout
        W1 = th[i:i+nh*nin].reshape(nh, nin); i += nh*nin
        b1 = th[i:i+nh]; i += nh
        W2 = th[i:i+nout*nh].reshape(nout, nh); i += nout*nh
        b2 = th[i:i+nout]
        return W1, b1, W2, b2
    @property
    def nparams(self): return self.theta.size
    def fwd_n(self, Xn, th=None):            # normalised in/out
        W1, b1, W2, b2 = self.unpack(th)
        H = np.tanh(Xn @ W1.T + b1)
        return H @ W2.T + b2, H
    def __call__(self, X):
        Yn, _ = self.fwd_n((X - self.xm)/self.xs)
        return Yn*self.ys + self.ym
    def jac(self, Xn, th=None):
        """Jacobian of all normalised outputs wrt theta: shape (N*nout, P)"""
        W1, b1, W2, b2 = self.unpack(th)
        N = Xn.shape[0]; nh, nin, nout = self.nh, self.nin, self.nout
        H = np.tanh(Xn @ W1.T + b1); dH = 1 - H**2
        Jall = []
        for o in range(nout):
            g = dH * W2[o]                                  # N x nh
            JW1 = (g[:, :, None] * Xn[:, None, :]).reshape(N, -1)
            Jb1 = g
            JW2 = np.zeros((N, nout*nh)); JW2[:, o*nh:(o+1)*nh] = H
            Jb2 = np.zeros((N, nout)); Jb2[:, o] = 1
            Jall.append(np.hstack([JW1, Jb1, JW2, Jb2]))
        return np.vstack(Jall)
    def fit_norm(self, X, Y):
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-9
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-9
    def train_lm(self, X, Y, Xv=None, Yv=None, epochs=200, mu=1e-2, reg=1e-6, verbose=True, patience=12):
        Xn = (X - self.xm)/self.xs; Yn = (Y - self.ym)/self.ys
        if Xv is not None: Xvn = (Xv - self.xm)/self.xs; Yvn = (Yv - self.ym)/self.ys
        def res(th, A, B):
            P_, _ = self.fwd_n(A, th); return (P_ - B).T.ravel()
        e = res(self.theta, Xn, Yn); sse = e @ e
        best_v = np.inf; best_th = self.theta.copy(); bad = 0; hist = []
        for ep in range(epochs):
            Jm = self.jac(Xn)
            JTJ = Jm.T @ Jm; g = Jm.T @ e
            while True:
                A = JTJ + (mu + reg) * np.eye(self.nparams)
                step = np.linalg.solve(A, g)
                th_new = self.theta - step
                e_new = res(th_new, Xn, Yn); sse_new = e_new @ e_new
                if sse_new < sse:
                    self.theta, e, sse = th_new, e_new, sse_new; mu = max(mu/10, 1e-9); break
                mu *= 10
                if mu > 1e10: break
            mse_t = sse/e.size
            if Xv is not None:
                ev = res(self.theta, Xvn, Yvn); mse_v = ev @ ev / ev.size
                hist.append((mse_t, mse_v))
                if mse_v < best_v - 1e-9: best_v = mse_v; best_th = self.theta.copy(); bad = 0
                else: bad += 1
                if verbose and ep % 10 == 0: print('  ep %3d  mse_train %.3e  mse_val %.3e  mu %.1e' % (ep, mse_t, mse_v, mu), flush=True)
                if bad >= patience: break
            if mu > 1e10: break
        if Xv is not None: self.theta = best_th
        return np.array(hist)
    def save(self, f):
        np.savez(f, theta=self.theta, shape=[self.nin, self.nh, self.nout], xm=self.xm, xs=self.xs, ym=self.ym, ys=self.ys)
    @staticmethod
    def load(f):
        d = np.load(f); nin, nh, nout = d['shape']
        m = MLP(int(nin), int(nh), int(nout)); m.theta = d['theta']
        m.xm, m.xs, m.ym, m.ys = d['xm'], d['xs'], d['ym'], d['ys']; return m
