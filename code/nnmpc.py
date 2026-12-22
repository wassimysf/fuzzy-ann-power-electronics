"""Neural-network model predictive controller (NN-MPC) built on the identified NARX model.
Decision variables: two current-reference moves (u held for n1 steps, then u2 to the horizon end).
Offset-free: filtered one-step prediction error is injected as an increment disturbance."""
import numpy as np
from nnlib import MLP
from plant import P
IMAX = P['Imax']

class NNMPC:
    name = 'NN-MPC'
    def __init__(self, model='../data/narx_par_r3.npz', nlag=3, N=20, n1=3, lam=0.08,
                 gamma=0.3, rho=5.0, iters=3, dmode='ramp', decay=1.0):
        self.m = MLP.load(model); self.n = nlag
        W1, b1, W2, b2 = self.m.unpack()
        self.W1 = W1/self.m.xs; self.b1 = b1 - (W1*self.m.xm/self.m.xs).sum(1)
        self.W2 = W2*self.m.ys[:, None]; self.b2 = b2*self.m.ys + self.m.ym
        self.N, self.n1, self.lam, self.gamma, self.rho, self.iters = N, n1, lam, gamma, rho, iters
        self.dmode, self.decay = dmode, decay
        self.cgrid = np.array([-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0])
        nh, nin = self.W1.shape
        self.macs = (iters*3 + len(self.cgrid))*N*(nh*nin + 2*nh + nh) + 4*(nh*nin + 2*nh)
        self.reset(0.0)
    def reset(self, u0):
        self.hv = None; self.hi = None; self.hu = [u0]*self.n; self.u_prev = u0
        self.eps_v = 0.0; self.eps_i = 0.0; self.vpred = None; self.ipred = None
    def f(self, X):
        H = np.tanh(X @ self.W1.T + self.b1)
        return H @ self.W2.T + self.b2
    def predict(self, hv, hi, hu, useq, vin):
        B, N = useq.shape; n = self.n
        V = [np.full(B, x) for x in hv]; I = [np.full(B, x) for x in hi]; U = [np.full(B, x) for x in hu]
        # hv[0] = newest
        Vout = np.empty((B, N)); Iout = np.empty((B, N)); vinv = np.full(B, vin)
        for j in range(N):
            U = [useq[:, j]] + U[:n-1]
            X = np.stack(V + I + U + [vinv], -1)
            d = self.f(X)
            ev = self.eps_v*(self.decay**j); ei = self.eps_i*(self.decay**j)
            vn = V[0] + d[:, 0] + ev; inn = np.maximum(I[0] + d[:, 1] + ei, 0.0)
            V = [vn] + V[:n-1]; I = [inn] + I[:n-1]
            Vout[:, j] = vn; Iout[:, j] = inn
        return Vout, Iout
    def seq(self, z):
        return np.concatenate([np.repeat(z[:, :1], self.n1, 1), np.repeat(z[:, 1:2], self.N-self.n1, 1)], 1)
    def residuals(self, z, V, I, r):
        du0 = z[:, 0] - self.u_prev; du1 = z[:, 1] - z[:, 0]; sl = np.sqrt(self.lam)
        return np.concatenate([(r - V)/np.sqrt(self.N), sl*du0[:, None], sl*du1[:, None],
                               np.sqrt(self.rho)*np.maximum(I - IMAX, 0)/np.sqrt(self.N)], 1)
    def __call__(self, vref, vo, iL, vin):
        n = self.n
        if self.hv is None: self.hv = [vo]*n; self.hi = [iL]*n
        else: self.hv = [vo] + self.hv[:n-1]; self.hi = [iL] + self.hi[:n-1]
        if self.vpred is not None:
            self.eps_v += self.gamma*(vo - self.vpred); self.eps_i += self.gamma*(iL - self.ipred)
        # coarse candidate search (avoids the RHP-zero local minimum at the current limits)
        cand = np.clip(self.u_prev + self.cgrid, 0.0, IMAX)
        Zc = np.stack([cand, cand], 1)
        Vc, Ic = self.predict(self.hv, self.hi, self.hu, self.seq(Zc), vin)
        Rc = self.residuals(Zc, Vc, Ic, vref)
        z = Zc[np.argmin((Rc**2).sum(1))].astype(float); h = 1e-3
        for it in range(self.iters):
            hs = np.where(z + h > IMAX, -h, h)
            Z = np.array([z, z + [hs[0], 0], z + [0, hs[1]]])
            V, I = self.predict(self.hv, self.hi, self.hu, self.seq(Z), vin)
            R = self.residuals(Z, V, I, vref)
            r0 = R[0]; Jm = np.stack([(R[1]-r0)/hs[0], (R[2]-r0)/hs[1]], 1)
            z = np.clip(z - np.linalg.solve(Jm.T @ Jm + 1e-6*np.eye(2), Jm.T @ r0), 0.0, IMAX)
        u = float(z[0])
        Vp, Ip = self.predict(self.hv, self.hi, self.hu, np.array([[u]]), vin)
        self.vpred, self.ipred = Vp[0, 0], Ip[0, 0]
        self.hu = [u] + self.hu[:n-1]; self.u_prev = u
        return u
