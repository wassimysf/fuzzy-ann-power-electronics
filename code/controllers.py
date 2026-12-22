import numpy as np
from plant import P

Tv = P['Tv']; IMAX = P['Imax']

class PIController:
    name = 'PI'
    def __init__(self, Kp=None, Ki=None):
        g = np.load('../data/pi_gains.npy')
        self.Kp = g[0] if Kp is None else Kp
        self.Ki = g[1] if Ki is None else Ki
        self.xi = 0.0
    def reset(self, u0):
        self.xi = u0
    def __call__(self, vref, vo, iL, vin):
        e = vref - vo
        xi = self.xi + self.Ki*Tv*e
        u = self.Kp*e + xi
        if u > IMAX:
            u = IMAX
            if e < 0: self.xi = xi
        elif u < 0:
            u = 0.0
            if e > 0: self.xi = xi
        else:
            self.xi = xi
        return u


# ------------------------------------------------------------------
#  Mamdani fuzzy-PI (course notation: TN, PN, Z, PP, TP)
# ------------------------------------------------------------------
LABELS = ['TN', 'PN', 'Z', 'PP', 'TP']
# canonical rule table of Chapter 5, Exercise 2 (rows: de, cols: e)
RULES = np.array([[0, 0, 1, 1, 2],
                  [0, 1, 1, 2, 3],
                  [1, 1, 2, 3, 3],
                  [1, 2, 3, 3, 4],
                  [2, 3, 3, 4, 4]])

def tri(x, a, b, c):
    return np.maximum(np.minimum((x - a)/(b - a + 1e-12), (c - x)/(c - b + 1e-12)), 0.0)

class FuzzySets:
    def __init__(self, peaks):
        self.p = np.asarray(peaks, float)
    def mu(self, x):
        p = self.p; x = np.clip(x, p[0], p[-1])
        m = np.zeros(len(p))
        for i in range(len(p)):
            a = p[i-1] if i > 0 else p[0] - 1.0
            c = p[i+1] if i < len(p)-1 else p[-1] + 1.0
            if i == 0 and x <= p[0]: m[i] = 1.0
            elif i == len(p)-1 and x >= p[-1]: m[i] = 1.0
            else: m[i] = tri(x, a, p[i], c)
        return m

def mamdani(e, de, Ein, DEin, Uout, ygrid):
    """min implication, max aggregation, centroid defuzzification"""
    me, mde = Ein.mu(e), DEin.mu(de)
    agg = np.zeros_like(ygrid)
    outmf = [Uout_mf(Uout, k, ygrid) for k in range(5)]
    for i in range(5):          # de
        for j in range(5):      # e
            w = min(me[j], mde[i])
            if w > 0:
                agg = np.maximum(agg, np.minimum(w, outmf[RULES[i, j]]))
    s = agg.sum()
    return 0.0 if s == 0 else float((agg*ygrid).sum()/s)

OUT_HW = 0.5   # symmetric output triangles (half-width), as in Chapter 5 examples
def Uout_mf(U, k, y):
    p = U.p
    return tri(y, p[k] - OUT_HW, p[k], p[k] + OUT_HW)

class FuzzyPI:
    """Incremental fuzzy-PI: u(k) = u(k-1) + Gdu * FLC(Ge*e, Gde*de).
    Implemented as a 2-D look-up table with bilinear interpolation
    (exactly how it would be deployed on a DSP)."""
    name = 'FLC'
    def __init__(self, Ge=1/4.0, Gde=None, Gdu=None, pin=(-1, -0.4, 0, 0.4, 1),
                 pout=(-1, -0.3, 0, 0.3, 1), n=201, equiv=None):
        self.Ein = FuzzySets(pin); self.DEin = FuzzySets(pin); self.U = FuzzySets(pout)
        self.grid = np.linspace(-1, 1, n)
        y = np.linspace(-1.6, 1.6, 641)
        self.ygrid = y
        self.lut = np.array([[mamdani(e, de, self.Ein, self.DEin, self.U, y) for e in self.grid] for de in self.grid])
        # local slopes at origin (for PI-equivalent scaling)
        h = self.grid[1]-self.grid[0]; c = n//2
        self.alpha = (self.lut[c, c+1]-self.lut[c, c-1])/(2*h)   # d/de_n  (error)
        self.beta = (self.lut[c+1, c]-self.lut[c-1, c])/(2*h)    # d/dde_n (change of error)
        self.Ge = Ge
        if equiv is not None:                 # match a PI near the origin
            Kp, Ki = equiv
            self.Gdu = Ki*Tv/(self.alpha*Ge)
            self.Gde = Kp/(self.Gdu*self.beta)
        else:
            self.Gde, self.Gdu = Gde, Gdu
        self.u = 0.0; self.e_prev = 0.0
    def surface(self, e_n, de_n):
        g = self.grid; n = len(g)
        x = (np.clip(e_n, -1, 1)+1)/2*(n-1); y = (np.clip(de_n, -1, 1)+1)/2*(n-1)
        i0 = int(min(np.floor(x), n-2)); j0 = int(min(np.floor(y), n-2))
        fx = x-i0; fy = y-j0
        L = self.lut
        return ((1-fx)*(1-fy)*L[j0, i0] + fx*(1-fy)*L[j0, i0+1] + (1-fx)*fy*L[j0+1, i0] + fx*fy*L[j0+1, i0+1])
    def reset(self, u0):
        self.u = u0; self.e_prev = 0.0
    def __call__(self, vref, vo, iL, vin):
        e = vref - vo
        du = self.Gdu*self.surface(self.Ge*e, self.Gde*(e - self.e_prev))
        self.e_prev = e
        self.u = float(np.clip(self.u + du, 0.0, IMAX))
        return self.u
