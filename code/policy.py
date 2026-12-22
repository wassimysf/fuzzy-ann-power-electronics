"""Distilled ANN policy (student) imitating the NN-MPC (teacher).
Equilibrium-preserving structure: du = g(x) - g(x|e=0)  => integral action, zero steady-state error."""
import numpy as np
from nnlib import MLP
from plant import P
IMAX = P['Imax']
EIDX = [0, 1]                      # indices of error features

def features(vref, vo, iL, vin, hist):
    """hist: dict with e1 (previous error), i1 (previous iL), u1, u2"""
    return np.array([vref - vo, hist['e1'], vo, iL, hist['i1'], vin, hist['u1'], hist['u1'] - hist['u2']])

class ANNPolicy:
    name = 'ANN'
    def __init__(self, net=None, nh=10):
        self.net = net if net is not None else MLP(8, nh, 1, seed=5)
        self.reset(0.0)
    @property
    def macs(self):
        return 2*(self.net.nin*self.net.nh + 2*self.net.nh + self.net.nh)
    def reset(self, u0):
        self.h = dict(e1=0.0, i1=None, u1=u0, u2=u0)
    def g(self, X):
        return self.net(X)[:, 0]
    def delta(self, X):
        X0 = X.copy(); X0[:, EIDX] = 0.0
        return self.g(X) - self.g(X0)
    def __call__(self, vref, vo, iL, vin):
        if self.h['i1'] is None: self.h['i1'] = iL
        x = features(vref, vo, iL, vin, self.h)[None, :]
        u = float(np.clip(self.h['u1'] + self.delta(x)[0], 0.0, IMAX))
        self.h = dict(e1=vref - vo, i1=iL, u1=u, u2=self.h['u1'])
        return u

def train_policy(net, X, Y, Xv, Yv, epochs=200, mu=1e-2):
    """LM on the difference structure y = g(x) - g(x0)"""
    X0 = X.copy(); X0[:, EIDX] = 0; Xv0 = Xv.copy(); Xv0[:, EIDX] = 0
    n = lambda A: (A - net.xm)/net.xs
    Xn, X0n, Xvn, Xv0n = n(X), n(X0), n(Xv), n(Xv0)
    ys = net.ys[0]
    def pred(th, A, A0): return (net.fwd_n(A, th)[0][:, 0] - net.fwd_n(A0, th)[0][:, 0])*ys
    e = pred(net.theta, Xn, X0n) - Y; sse = e @ e; best = (np.inf, net.theta.copy()); bad = 0
    for ep in range(epochs):
        Jm = (net.jac(Xn) - net.jac(X0n))*ys
        JTJ = Jm.T @ Jm; gr = Jm.T @ e
        while True:
            th = net.theta - np.linalg.solve(JTJ + mu*np.eye(net.nparams), gr)
            en = pred(th, Xn, X0n) - Y
            if en @ en < sse: net.theta, e, sse = th, en, en @ en; mu = max(mu/10, 1e-9); break
            mu *= 10
            if mu > 1e10: break
        ev = pred(net.theta, Xvn, Xv0n) - Yv; mv = ev @ ev/len(ev)
        if mv < best[0]: best = (mv, net.theta.copy()); bad = 0
        else: bad += 1
        if bad > 15 or mu > 1e10: break
    net.theta = best[1]
    return sse/len(Y), best[0]
