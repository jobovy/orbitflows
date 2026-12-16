"""MWPotential2014 (galpy internal units, Phi and its gradient) in torch, and the
two training targets: the 1D vertical problem and the axisymmetric 3D one."""
import math
import numpy as np
import torch
from galpy.potential import MWPotential2014, evaluatePotentials


class MW14:
    """closed forms: cut-off power-law bulge, Miyamoto-Nagai disc, NFW halo"""

    def __init__(self):
        b, d, h = [MWPotential2014[i] for i in range(3)]
        self.al, self.rc, self.Ab = float(b.alpha), float(b.rc), float(b._amp)
        self.Ad, self.a, self.b = float(d._amp), float(d._a), float(d._b)
        self.Ah, self.ah = float(h._amp), float(h.a)

    def __call__(self, R, z, lam=None):
        """Phi, dPhi/dR, dPhi/dz; lam (N, 3): ln of the disc's mass, scale length
        and scale height relative to MWPotential2014"""
        Ad, a, b = self.Ad, self.a, self.b
        if lam is not None:
            Ad, a, b = (q * torch.exp(lam[:, i]) for i, q in enumerate((Ad, a, b)))
        r2 = R * R + z * z
        r = torch.sqrt(r2)
        # bulge: rho = A r^-al exp(-(r/rc)^2); M(<r) and the outer shell integral
        x = r2 / self.rc**2
        s1, s2 = 1.5 - self.al / 2, 1.0 - self.al / 2
        g1 = torch.special.gammainc(torch.full_like(x, s1), x) * math.gamma(s1)
        g2 = torch.special.gammaincc(torch.full_like(x, s2), x) * math.gamma(s2)
        M = 2 * math.pi * self.Ab * self.rc ** (3 - self.al) * g1
        Pb = -M / r - 2 * math.pi * self.Ab * self.rc ** (2 - self.al) * g2
        Fb = M / (r2 * r)  # dPhi/dr / r
        sb = torch.sqrt(z * z + b**2)
        den = R * R + (a + sb) ** 2
        Pd = -Ad / torch.sqrt(den)
        Fd = Ad / den**1.5
        Ph = -self.Ah * torch.log1p(r / self.ah) / r
        Fh = self.Ah * (torch.log1p(r / self.ah) / r - 1 / (self.ah + r)) / r2
        F = Fb + Fh
        return Pb + Pd + Ph, R * (F + Fd), z * (F + Fd * (a + sb) / sb)


class Vertical1D:
    """H = p^2/2 + Phi(1, z) - Phi(1, 0);  X = z, p = v_z"""

    def __init__(self):
        self.mw = MW14()

    def K(self, X, p, Lz=None, grad=False):
        one = torch.ones_like(X[:, 0])
        lam = None if Lz is None or Lz.ndim == 1 else Lz[:, 1:]  # disc parameters
        P, _, Fz = self.mw(one, X[:, 0], lam)
        P0 = self.mw(one, 0 * one, lam)[0] if lam is not None else self.mw(one[:1], 0 * one[:1])[0]
        K = 0.5 * p[:, 0] ** 2 + P - P0
        return (K, Fz[:, None], p) if grad else K


class Circular:
    """Rg(Lz) of the circular orbit and dlnRg/dlnLz, to round-off (Newton)"""

    def __init__(self, mw):
        self.mw = mw
        self.lr = np.linspace(np.log(0.02), np.log(20), 4000)
        R = torch.as_tensor(np.exp(self.lr))
        _, FR, _ = mw(R, 0 * R)
        self.lL = np.log((R**1.5 * torch.sqrt(FR)).numpy())

    def __call__(self, Lz, lam=None):
        l = torch.log(Lz)
        self.lam = lam
        x = torch.as_tensor(np.interp(l.detach().cpu().numpy(), self.lL, self.lr), device=Lz.device)
        for _ in range(4 if lam is None else 7):
            f, df = self._f(x)
            x = x - (f - l.detach()) / df
        if Lz.requires_grad:  # one more step, which carries the derivative
            f, df = self._f(x)
            x = x - (f - l) / df
            return torch.exp(x), 1.0 / self._f(x, graph=True)[1]
        return torch.exp(x), 1.0 / self._f(x)[1]

    def _f(self, x, graph=False):
        """ln Lcirc(ln R) and its slope"""
        with torch.enable_grad():
            if not graph:
                x = x.detach().requires_grad_(True)
            R = torch.exp(x)
            f = 1.5 * x + 0.5 * torch.log(self.mw(R, 0 * R, self.lam)[1])
            df = torch.autograd.grad(f.sum(), x, create_graph=graph)[0]
        return (f, df) if graph else (f.detach(), df.detach())


class Axi3D:
    """Dimensionless meridional coordinates at fixed Lz, with Rg = Rg(Lz):

       X_1 = ln(R/Rg),       p_1 = R pR / Lz
       X_2 = asinh(z/b0),    p_2 = pz sqrt(z^2 + b0^2) / Lz      (b0 > 0)
       X_2 = z/Rg,           p_2 = Rg pz / Lz                    (b0 = 0)

    The map (R,z,phi,pR,pz,Lz) -> (X, P = Lz p, phi') is canonical with
       phi' = phi - D dlnRg/dLz,  D = R pR (b0 > 0) or R pR + z pz (b0 = 0)."""

    def __init__(self, b0=0.0):
        self.b0 = b0
        self.mw = MW14()
        self.circ = Circular(self.mw)

    def _dil(self, R, pR, z, pz):
        return R * pR + (0.0 if self.b0 else z * pz)

    @staticmethod
    def split(Lz):
        """Lz (N,) or (N, 1 + n_lam) -> Lz, lam"""
        return (Lz, None) if Lz.ndim == 1 else (Lz[:, 0], Lz[:, 1:])

    def to_flow(self, R, pR, z, pz, phi, Lz):
        Lz, lam = self.split(Lz)
        Rg, dl = self.circ(Lz, lam)
        if self.b0:
            X2, p2 = torch.asinh(z / self.b0), pz * torch.sqrt(z * z + self.b0**2)
        else:
            X2, p2 = z / Rg, Rg * pz
        X = torch.stack([torch.log(R / Rg), X2], -1)
        p = torch.stack([R * pR, p2], -1) / Lz[:, None]
        return X, p, phi - self._dil(R, pR, z, pz) * dl / Lz

    def _z(self, X2, Rg):
        """z and dz/dX_2"""
        if self.b0:
            return self.b0 * torch.sinh(X2), self.b0 * torch.cosh(X2)
        return Rg * X2, Rg

    def from_flow(self, X, p, phi, Lz):
        Lz, lam = self.split(Lz)
        Rg, dl = self.circ(Lz, lam)
        R = Rg * torch.exp(X[:, 0])
        z, dz = self._z(X[:, 1], Rg)
        pR, pz = Lz * p[:, 0] / R, Lz * p[:, 1] / dz
        return R, pR, z, pz, phi + self._dil(R, pR, z, pz) * dl / Lz

    def K(self, X, p, Lz, grad=False):
        Lz, lam = self.split(Lz)
        Rg = self.circ(Lz, lam)[0]
        R = Rg * torch.exp(X[:, 0])
        z, dz = self._z(X[:, 1], Rg)
        P, FR, Fz = self.mw(R, z, lam)
        kR, kz = (Lz / R) ** 2, (Lz / dz) ** 2
        K = 0.5 * kR * (1 + p[:, 0] ** 2) + 0.5 * kz * p[:, 1] ** 2 + P
        if not grad:
            return K
        kX2 = dz * Fz
        if self.b0:
            kX2 = kX2 - kz * p[:, 1] ** 2 * torch.tanh(X[:, 1])
        kX = torch.stack([R * FR - kR * (1 + p[:, 0] ** 2), kX2], -1)
        return K, kX, torch.stack([kR * p[:, 0], kz * p[:, 1]], -1)
