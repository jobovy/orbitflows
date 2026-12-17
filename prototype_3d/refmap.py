"""The refinement as an exactly canonical map with an inverse, stored once.

On the flow's tori H = H0(J) + sum_k H_k(J) exp(i k.theta).  H0 and the H_k are
tabulated on a grid of actions (quintic splines in sqrt J_R, ln L_z, sqrt J_z) and
    W(theta, J') = sum_k H_k(J') T(|k.Omega| / Omega_R) / (i k.Omega) exp(i k.theta),
Omega = dH0/dJ', with T a smooth step from 0 to 1 that leaves out the resonances.
W generates the map (J, theta) <-> (J', theta') in mixed variables,
    J = J' - dW/dtheta(theta, J'),    theta' = theta - dW/dJ'(theta, J'),
which is canonical whatever the errors of H_k, because every derivative is that of
the one function W.  Both directions are fixed-point iterations.
Usage: refmap.py table CK OUT nR nL nz N NPROC
       refmap.py test CK TABLE EVAL.npz OUT"""
import json
import sys
import time
import warnings
import numpy as np
import torch
from scipy.interpolate import BSpline, make_interp_spline
from make_data import JR, JZ, LZ

LO = np.array([0.02, np.log(0.98 * LZ[0]), 0.02])
HI = np.array([np.sqrt(1.03 * JR[1]), np.log(1.02 * LZ[1]), np.sqrt(1.03 * JZ[1])])
TAPER = (0.015, 0.045)
DEG = 5


def to_s(J):
    return np.array([np.sqrt(J[0]), np.log(J[1]), np.sqrt(J[2])])


def from_s(s):
    return np.array([s[0] ** 2, np.exp(s[1]), s[2] ** 2])


_M = None


def _toy(a):
    """points of the toy tori J (3, n) on the grid of angles, theta_z in [0, pi)"""
    global _M
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    if _M is None:
        from evaluate import Map
        _M = Map()
    J, N = a
    g = 2 * np.pi * np.arange(N) / N
    th = np.array([np.repeat(g, N // 2), np.zeros(N * N // 2), np.tile(g[: N // 2], N)])
    n, m = J.shape[1], th.shape[1]
    JJ = np.repeat(J, m, 1)
    return J, np.array(_M.toy.xv(JJ, np.tile(th, n)))


def table(ck, out, n, N, nproc, keep=1e-2, dev="cuda"):
    from multiprocessing import get_context
    from evaluate import Map
    ax1 = [np.linspace(LO[i], HI[i], n[i]) for i in range(3)]
    J = from_s(np.array([a.ravel() for a in np.meshgrid(*ax1, indexing="ij")]))
    M, t = Map(ck), time.time()
    flow, ax = M.flow.to(dev), M.ax
    nt, H = J.shape[1], []
    c = lambda a: torch.as_tensor(a, device=dev)
    with get_context("spawn").Pool(nproc) as p:
        for i, (Jb, x) in enumerate(p.imap(_toy, [(J[:, j : j + 8], N) for j in range(0, nt, 8)])):
            L = c(np.repeat(Jb[1], N * N // 2))
            K = []
            for s in torch.arange(len(L), device=dev).split(131072):
                X, q, f = ax.to_flow(*(c(a)[s] for a in x), L[s])
                X, q, _ = flow.apply(X, q, L[s], f)
                K.append(ax.K(X, q, L[s]))
            h = torch.fft.rfft2(torch.cat(K).reshape(-1, N, N // 2)) / (N * N // 2)
            H.append(h.cpu().numpy())
            if i % 100 == 0:
                print("%d / %d tori, %.0f s" % (8 * (i + 1), nt, time.time() - t), flush=True)
    H = np.concatenate(H)  # (nt, N, N/4 + 1): k_R, and k_z = 0, 2, 4, ...
    kR, kz = np.meshgrid(np.fft.fftfreq(N, 1 / N), 2 * np.arange(N // 4 + 1), indexing="ij")
    H0 = H[:, 0, 0].real
    ok = (np.abs(kR) < N // 2) & (kz < N // 2) & ((kR != 0) | (kz != 0))
    H, kR, kz = H[:, ok], kR[ok], kz[ok]
    # keep the harmonics that matter for the actions (their mean share over the tori)
    Om = Spl(ax1, H0).grad_at_nodes()
    d = np.abs(kR[None] * Om[0][:, None] + kz[None] * Om[2][:, None]) / Om[0][:, None]
    a2 = (np.abs(H) * np.maximum(np.abs(kR), kz) / np.maximum(d, 0.05)) ** 2
    a2 = (a2 / a2.sum(1, keepdims=True)).mean(0)
    o = np.argsort(a2)
    use = np.sort(o[np.cumsum(a2[o]) > keep**2])
    print("%d of %d harmonics, %.0f s" % (len(use), len(kR), time.time() - t))
    np.savez(out, ax0=ax1[0], ax1=ax1[1], ax2=ax1[2], H0=H0, H=H[:, use].astype(np.complex64), kR=kR[use], kz=kz[use], N=N)


class Spl:
    """tensor quintic spline of f (prod n, ...) with its value, gradient and Hessian"""

    def __init__(self, axs, f):
        self.axs, n = axs, [len(a) for a in axs]
        c = np.asarray(f).reshape(*n, -1)
        for i in range(3):
            s = make_interp_spline(axs[i], c, k=DEG, axis=i)
            c = np.moveaxis(s.c, 0, i)
        self.c, self.t = c, [make_interp_spline(a, a, k=DEG).t for a in axs]

    def basis(self, i, x, nu):
        """(first index, values) of the DEG+1 B-splines at x"""
        t = self.t[i]
        l = np.clip(np.searchsorted(t, x, side="right") - 1, DEG, len(t) - DEG - 2)
        B = np.zeros((len(x), DEG + 1))
        for j in range(DEG + 1):
            for m in np.unique(l):
                s = l == m
                B[s, j] = BSpline(t, np.eye(len(t) - DEG - 1)[m - DEG + j], DEG, extrapolate=True)(x[s], nu)
        return l - DEG, B

    def grad_at_nodes(self):
        s = np.array([a.ravel() for a in np.meshgrid(*self.axs, indexing="ij")])
        return _dJ(s, [self(s, nu)[:, 0] for nu in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])

    def __call__(self, s, nu=(0, 0, 0)):
        o, B = zip(*(self.basis(i, s[i], nu[i]) for i in range(3)))
        r = np.arange(DEG + 1)
        return np.einsum("pabcf,pa,pb,pc->pf", self.c[(o[0][:, None] + r)[:, :, None, None], (o[1][:, None] + r)[:, None, :, None],
                                                      (o[2][:, None] + r)[:, None, None, :]], *B, optimize=True)


def _dJ(s, g):
    """d/d(J_R, L_z, J_z) from d/ds"""
    return np.array([g[0] / (2 * s[0]), g[1] / np.exp(s[1]), g[2] / (2 * s[2])])


class Gen:
    """W(theta, J) and its first derivatives at points, from the table"""

    def __init__(self, fn, dev="cpu", chunk=4096):
        d = np.load(fn)
        axs, self.dev, self.chunk = [d["ax0"], d["ax1"], d["ax2"]], dev, chunk
        self.h0 = Spl(axs, d["H0"])
        sp = Spl(axs, d["H"].astype(complex))
        self.sp, c = sp, sp.c.reshape(-1, sp.c.shape[-1])
        self.n = sp.c.shape[:3]
        t = lambda a: torch.as_tensor(a, device=dev)
        self.cr, self.ci = t(c.real.copy()), t(c.imag.copy())  # (nodes, nk)
        self.kR, self.kz = t(d["kR"].copy()), t(d["kz"].astype(float))
        self.w = 1.0 + (self.kz > 0)  # the harmonics with k_z < 0 are the conjugates
        self.lo, self.hi = np.array([a[0] for a in axs]), np.array([a[-1] for a in axs])

    def omega(self, s):
        """Omega (3, n) and dOmega_i/dJ_j (3, 3, n)"""
        f = lambda *nu: self.h0(s, nu)[:, 0]
        e = np.eye(3, dtype=int)
        g = [f(*e[i]) for i in range(3)]
        O = _dJ(s, g)
        h = np.array([[f(*(e[i] + e[j])) for j in range(3)] for i in range(3)])
        a = np.array([1 / (2 * s[0]), np.exp(-s[1]), 1 / (2 * s[2])])  # ds/dJ
        D = h * a[:, None] * a[None]
        for i, q in enumerate((-1 / s[0], -np.ones_like(s[1]), -1 / s[2])):  # d ln a_i/ds_i
            D[i, i] += g[i] * a[i] ** 2 * q
        return O, D

    def __call__(self, th, J, dJ=True):
        """dW/dtheta (3, n) and dW/dJ (3, n) at theta (3, n), J (3, n)"""
        s = to_s(J)
        self.outside = getattr(self, "outside", 0) + int(((s < self.lo[:, None] - 1e-9) | (s > self.hi[:, None] + 1e-9)).any(0).sum())
        s = np.clip(s, self.lo[:, None] - 0.02, self.hi[:, None] + 0.02)
        s[[0, 2]] = np.maximum(s[[0, 2]], 0.01)
        O, D = self.omega(s)
        o, B = zip(*(zip(*(self.sp.basis(i, s[i], nu) for nu in (0, 1))) for i in range(3)))
        o = np.array([a[0] for a in o])
        cell = (o[0] * self.n[1] + o[1]) * self.n[2] + o[2]
        r = np.arange(DEG + 1)
        off = ((r[:, None, None] * self.n[1] + r[:, None]) * self.n[2] + r).ravel()
        out = np.zeros((6, J.shape[1]))
        t = lambda a: torch.as_tensor(a, device=self.dev)
        sc = np.array([1 / (2 * s[0]), np.exp(-s[1]), 1 / (2 * s[2])])
        for c in np.unique(cell):
            idx = torch.as_tensor(c + off, device=self.dev)
            C = torch.stack([self.cr[idx], self.ci[idx]])
            for q in np.array_split(np.flatnonzero(cell == c), 1 + (cell == c).sum() // self.chunk):
                b = lambda *nu: t(np.einsum("pa,pb,pc->pabc", *(B[i][nu[i]][q] for i in range(3))).reshape(len(q), -1))
                H = b(0, 0, 0) @ C  # (2, p, nk): real and imaginary part
                OR, Oz = t(O[0, q])[:, None], t(O[2, q])[:, None]
                x = self.kR * OR + self.kz * Oz
                u = ((x.abs() / OR - TAPER[0]) / (TAPER[1] - TAPER[0])).clamp(0, 1)
                T, dT = u**3 * (10 - 15 * u + 6 * u * u), 30 * u**2 * (1 - u) ** 2 / (TAPER[1] - TAPER[0])
                y = torch.where(u > 0, x, 1.0)
                g = T / y
                ph = t(th[0, q])[:, None] * self.kR + t(th[2, q])[:, None] * self.kz
                cs, sn = torch.cos(ph) * self.w, torch.sin(ph) * self.w
                re, im = H[0] * cs - H[1] * sn, H[0] * sn + H[1] * cs  # H_k exp(i k.theta)
                out[0, q] = (re * g * self.kR).sum(1).cpu().numpy()
                out[2, q] = (re * g * self.kz).sum(1).cpu().numpy()
                if not dJ:
                    continue
                for i in range(3):
                    nu = [0, 0, 0]
                    nu[i] = 1
                    Hi = b(*nu) @ C
                    imi = (Hi[0] * sn + Hi[1] * cs) * t(sc[i, q])[:, None]
                    dR, dz = t(D[0, i, q])[:, None], t(D[2, i, q])[:, None]
                    dx = self.kR * dR + self.kz * dz
                    da = torch.sign(x) * dx / OR - x.abs() / OR**2 * dR  # d(|x|/Omega_R)
                    dg = dT * da / y - T / y**2 * dx
                    out[3 + i, q] = (imi * g + im * dg).sum(1).cpu().numpy()
        return out[:3], out[3:]


class RMap:
    """(J', theta') <-> (R, pR, z, pz, phi): toy, flow and refinement in one canonical map"""

    def __init__(self, M, gen, tol=1e-13, nit=40):
        self.M, self.gen, self.tol, self.nit = M, gen, tol, nit

    def _solve(self, f, x0, sc):
        """x = f(x) by fixed-point iteration"""
        x, act = x0.copy(), np.arange(x0.shape[1])
        for self.it in range(self.nit):
            y = f(x[:, act], act)
            e = np.abs((y - x[:, act]) / sc[:, act]).max(0)
            x[:, act] = y
            act = act[e > self.tol]
            if not len(act):
                break
        self.left = len(act)
        return x

    def to_flow(self, J1, th1):
        """(J', theta') -> (J, theta) of the flow's tori"""
        th = self._solve(lambda t, a: th1[:, a] + self.gen(t, J1[:, a])[1], th1, np.ones_like(th1))
        return J1 - self.gen(th, J1, False)[0], th

    def from_flow(self, J, th):
        J1 = self._solve(lambda j, a: J[:, a] + self.gen(th[:, a], j, False)[0], J, J)
        return J1, th - self.gen(th, J1)[1]

    def forward(self, J1, th1):
        return self.M.forward(*self.to_flow(J1, th1))

    def inverse(self, R, pR, z, pz, phi, Lz):
        return self.from_flow(*self.M.inverse(R, pR, z, pz, phi, Lz))


def symplectic(R, J, th, h=2.5e-5):
    """|M^T Omega M - Omega| of (J', theta') -> (J, theta) and of the full map, by
    8th-order differences; the step is small because W varies quickly across resonances"""
    from toy_canonical import symplectic_error

    def ref(y):
        a, b = R.to_flow(y[3:], y[:3])
        return np.array([*b, *a])

    def full(y):
        r, pR, z, pz, phi = R.forward(y[3:], y[:3])
        return np.array([r, phi, z, pR, y[4], pz])

    return {n: {g: symplectic_error(f, np.array([*th, *J]), g)[0] for g in (4 * h, h, h / 4)} for n, f in (("refinement", ref), ("full", full))}


def test(ck, tab, ev, out, dev="cpu"):
    from evaluate import Map, line, tn
    from make_data import angles, tori
    warnings.filterwarnings("ignore")
    M, d, S, t0 = Map(ck), np.load(ev), {}, time.time()
    R = RMap(M, Gen(tab, dev))
    rng = np.random.default_rng(3)
    # the energy on tori of the refined map: the held-out set of the flow
    h, n = torch.load("results/heldout.pt"), 256
    J, Eref = h["J"].numpy().T, h["Eref"].numpy()
    a = angles(n, shift=(0.1, 0.77))
    JJ, th = np.repeat(J, n, 1), np.array([np.tile(a[0], 128), np.zeros(128 * n), np.tile(a[1], 128)])
    L = tn(JJ[1])
    for k, f in (("flow", M), ("refined", R)):
        x = f.forward(JJ, th)
        K = M.ax.K(*M.ax.to_flow(*(tn(q) for q in x), L)[:2], L).numpy().reshape(128, n)
        S["dH " + k] = K.std(1) / Eref
        print(k, "dH/(E-Ec): median %.2e 90%% %.2e max %.2e  %.0f s" % (*np.quantile(S["dH " + k], (0.5, 0.9, 1)), time.time() - t0), flush=True)
    # orbits
    J, orb, t = d["J"], d["orb"], d["t"]
    r = d["full_Om"][:, 2] / d["full_Om"][:, 0]
    near = (np.abs(r - 1) < 0.06) | (np.abs(r - 1.5) < 0.04)
    o = []
    for i in range(J.shape[1]):
        Jn, tn_ = R.inverse(*orb[i], np.full(orb.shape[2], J[1, i]))
        Om, e = line(t[i], tn_)
        o.append([*(Jn / J[:, i : i + 1]).std(1)[[0, 2]], *e.std(1), R.left])
    S["orbits"], S["near"] = np.array(o), near
    for lab, q in (("all", near | True), ("far", ~near), ("near", near)):
        print("%-5s" % lab, " ".join("%.1e" % x for x in np.median(S["orbits"][q], 0)[:5]), flush=True)
    print("orbits %.0f s, points not converged %d" % (time.time() - t0, S["orbits"][:, 5].sum()))
    # exactness
    J, th = np.array(tori(64, 0, seed=8)), rng.uniform(0, 2 * np.pi, (3, 64))
    J2, t2 = R.inverse(*R.forward(J, th), J[1])
    S["round J"], S["round theta"] = np.abs(J2 / J - 1).max(0), np.abs(np.angle(np.exp(1j * (t2 - th)))).max(0)
    for n, e in symplectic(R, J[:, :16], th[:, :16]).items():
        for g, v in e.items():
            S["sympl %s %g" % (n, g)] = v
    D = {k: [float(np.median(v)), float(np.max(v))] for k, v in S.items() if k not in ("orbits", "near")}
    for lab, q in (("all", near | True), ("far", ~near), ("near", near)):
        D["orbits " + lab] = np.median(S["orbits"][q], 0)[:5].tolist()
    D["seconds"] = time.time() - t0
    print(json.dumps(D, indent=1))
    json.dump(D, open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", **S)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3], [int(a) for a in sys.argv[4:7]], int(sys.argv[7]), int(sys.argv[8]))
    else:
        test(*sys.argv[2:])
