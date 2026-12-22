import json, copy, numpy as np
_CACHE = {}
from controllers import PIController, FuzzyPI
from nnmpc import NNMPC
from policy import ANNPolicy
from nnlib import MLP
def flc_final():
    x = json.load(open('../data/flc_robust.json'))['x']
    a = float(np.clip(x[0], 0.15, 0.85)); b = float(np.clip(x[1], 0.10, 0.85))
    pi = PIController()
    return FuzzyPI(Ge=10**x[2], pin=(-1, -a, 0, a, 1), pout=(-1, -b, 0, b, 1), n=201, equiv=(pi.Kp, pi.Ki))
def pi_opt():
    g = json.load(open('../data/pi_opt.json')); c = PIController(Kp=g['Kp'], Ki=g['Ki']); c.name = 'PI-opt'; return c
def make(name):
    if name == 'PI': return PIController()
    if name == 'PI-opt': return pi_opt()
    if name == 'FLC':
        if 'FLC' not in _CACHE: _CACHE['FLC'] = flc_final()
        c = copy.copy(_CACHE['FLC']); c.reset(0.0); return c
    if name == 'NN-MPC': return NNMPC(N=20, lam=0.2, gamma=0.1, decay=0.7)
    if name == 'ANN': return ANNPolicy(net=MLP.load('../data/policy.npz'))
NAMES = ['PI', 'FLC', 'NN-MPC', 'ANN']
