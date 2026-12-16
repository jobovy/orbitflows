"""1D: one flow for all discs.  Vertical MWPotential2014 at R = 1 with the disc's
mass, scale length and scale height as inputs of the flow (see run_1d.py for the
toy and its parameter term).

toy "fixed":   oscillator with omega(J) of the standard disc, for every disc
toy "matched": oscillator with the true omega(J; lam) of each disc
Usage: run_1d_params.py OUT fixed|matched L W seconds"""
import json
import sys
import time
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from make_data_params import HP, lams
from potential import Vertical1D
from symflow import LM, Flow

tg = Vertical1D()
T = lambda a: torch.as_tensor(np.array(a, dtype=float))
gl = lambda n, a: [0.5 * a * q for q in (np.polynomial.legendre.leggauss(n)[0] + 1, np.polynomial.legendre.leggauss(n)[1])]
(xg, wg), (xs, ws) = gl(200, np.pi / 2), gl(24, 1.0)


def con(lam, n):
    """the conditioning array: a dummy L_z = 1, then lam"""
    return torch.cat([torch.ones(n, 1), T(lam).reshape(-1, 3).expand(n, 3)], 1)


def force(z, lam):
    f = T(z).reshape(-1, 1)
    return tg.K(f, 0 * f, con(lam, len(f)), grad=True)[1][:, 0].numpy().reshape(np.shape(z))


def JOm(zm, lam):
    """J, Omega at the amplitudes zm (array)"""
    zm = np.atleast_1d(zm)
    z, c = zm[:, None] * np.sin(xg), zm[:, None] * np.cos(xg)
    d = (zm[:, None] - z)[..., None]
    v = np.sqrt(2 * (d * force(z[..., None] + d * xs, lam)) @ ws)
    return 2 / np.pi * (wg * v * c).sum(1), np.pi / 2 / (wg * c / v).sum(1)


class Osc:
    """oscillator with omega(J) = the vertical frequency in the disc lam"""

    def __init__(self, lam):
        zm = np.geomspace(4e-4, 0.9, 70)
        J, Om = JOm(zm, lam)
        self.lnw = CubicSpline(np.log(J), np.log(Om))
        self.kap, self.lnz = self.lnw.derivative(), CubicSpline(np.log(J), np.log(zm))

    def wk(self, J):
        return np.exp(self.lnw(np.log(J))), self.kap(np.log(J))

    def zv(self, the, J):
        w, _ = self.wk(J)
        return np.sqrt(2 * J / w) * np.cos(the), -np.sqrt(2 * J * w) * np.sin(the)

    def ellipse(self, th, J):
        """theta_e of the conjugate angle theta"""
        k, te = self.wk(J)[1], np.array(th, float)
        for _ in range(60):
            te = th + 0.5 * k * np.sin(2 * te)
        return te

    def inverse(self, z, v):
        J = 0.5 * (v**2 / nu0 + nu0 * z**2)
        for _ in range(60):
            w, k = self.wk(J)
            F, dF = 0.5 * (v**2 / w + w * z**2), 0.5 * k * (w * z**2 - v**2 / w)
            l = -(J - F) / (J - dF)
            J = J * np.exp(l)
            if np.abs(l).max() < 1e-15:
                break
        w, k = self.wk(J)
        te = np.arctan2(-v / np.sqrt(w), z * np.sqrt(w))
        return J, te, te - 0.5 * k * np.sin(2 * te)


std = Osc(np.zeros(3))
nu0 = float(JOm(1e-3, np.zeros(3))[1][0])

if __name__ == "__main__":
    out, kind, L, W, tmax = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])

    def tori(n, seed, wide):
        """n discs, one torus each, zmax (in the standard disc) 8 pc - 4 kpc"""
        lam = lams(n, seed, wide)
        u = np.random.default_rng(seed).permutation((np.arange(n) + 0.5) / n)
        zm = 0.03 * np.sinh(np.arcsinh(1e-3 / 0.03) + u * (np.arcsinh(0.5 / 0.03) - np.arcsinh(1e-3 / 0.03)))
        J = JOm(zm, np.zeros(3))[0]
        return lam, J, [std if kind == "fixed" else Osc(l) for l in lam]

    def points(lam, J, toys, the):
        zv = np.array([t.zv(the, j) for t, j in zip(toys, J)])  # (n, 2, nth)
        return (T(zv[:, 0].ravel())[:, None], T(zv[:, 1].ravel())[:, None],
                torch.cat([con(l, len(the)) for l in lam]))

    N, M = 512, 64  # the half period is enough: everything is mirror symmetric
    tr, he = tori(N, 5, 1.1), tori(128, 900, 1.0)
    X, p, c = points(*tr, np.pi * (np.arange(M) + 0.5) / M)
    Xh, ph, ch = points(*he, np.pi * (np.arange(256) + 0.25) / 256)
    flow = Flow(L, W, 1, [nu0], [(2.0, 60.0)], cond=True, seed=0).widen(HP)
    lm = LM(flow, X, p, c, T(nu0 * tr[1]), M, tg, chunk=8192, jac_dtype=torch.float32)

    def held(fl=None):
        a, b = (Xh, ph) if fl is None else fl.apply(Xh, ph, ch)[:2]
        K = tg.K(a, b, ch).reshape(128, -1)
        return (K.std(1, unbiased=False) / K.mean(1)).numpy()

    toy, log, t0, it = held(), [], time.time(), 0
    print(kind, "P", flow.P, "N", len(X), "toy held-out rms dH/E: median %.2e" % np.median(toy), flush=True)
    with torch.no_grad():
        while time.time() - t0 < tmax:
            it += 1
            L1, ok = lm.step()
            if it % 20 == 0 or not ok:
                e = held(flow)
                log.append((it, time.time() - t0, L1**0.5, np.median(e), e.max()))
                print("%d %.0fs train %.2e held median %.2e max %.2e lam %.1e" % (*log[-1], lm.lam), flush=True)
                torch.save(flow.state(), out + ".pt")
            if not ok and lm.lam > 1e3:
                break

        # orbits in 64 unseen discs
        R = {k: [] for k in ("dJ", "dth", "dthe", "dJtoy", "zmax", "Jbias")}
        for lam, J, o in list(zip(*he))[:64]:
            zm = float(np.exp(Osc(lam).lnz(np.log(J))))
            Jt, Om = (float(a[0]) for a in JOm(zm, lam))
            t = np.linspace(0, 2 * np.pi / Om, 400, endpoint=False)
            s = solve_ivp(lambda t, y: [y[1], -force(y[:1], lam)[0]], (0, t[-1]), [zm, 0.0], t_eval=t,
                          method="DOP853", rtol=1e-12, atol=1e-14).y
            z, v, _ = flow.apply(T(s[0])[:, None], T(s[1])[:, None], con(lam, 400), inverse=True)
            Jm, te, th = o.inverse(z[:, 0].numpy(), v[:, 0].numpy())
            off = lambda a: (lambda d: (d - d.mean()).std())(np.angle(np.exp(1j * (a - Om * t))))
            for k, a in zip(R, ((Jm / Jt).std(), off(th), off(te), (o.inverse(*s)[0] / Jt).std(), zm, Jm.mean() / Jt - 1)):
                R[k].append(a)
        R = {k: np.array(a) for k, a in R.items()}

        # turn one dial: Omega(J) = d<H>/dJ against quadrature
        dial = {}
        zz = np.geomspace(0.004, 0.45, 40)
        J = JOm(zz, np.zeros(3))[0]
        for i in range(3):
            for f in (-1, 0, 1):
                lam = np.zeros(3)
                lam[i] = f * HP[i]
                o = std if kind == "fixed" else Osc(lam)

                def E(J):
                    th = np.pi * (np.arange(256) + 0.5) / 256
                    a, b, q = points([lam] * len(J), J, [o] * len(J), th)
                    zv = np.array([o.zv(o.ellipse(th, j), j) for j in J])
                    a, b, _ = flow.apply(T(zv[:, 0].ravel())[:, None], T(zv[:, 1].ravel())[:, None], q)
                    return tg.K(a, b, q).reshape(len(J), -1).mean(1).numpy()

                h = 4e-3
                O = sum(w * E(J * (1 + m * h)) for m, w in ((1, 2 / 3), (-1, -2 / 3), (2, -1 / 12), (-2, 1 / 12))) / (h * J)
                dial[f"dial{i}{f}"] = np.array([J, O, np.exp(Osc(lam).lnw(np.log(J)))])
    md = lambda k: [float(np.median(R[k])), float(R[k].max())]
    S = dict(kind=kind, L=L, W=W, P=flow.P, iters=it, toy=float(np.median(toy)), held=float(log[-1][3]), heldmax=float(log[-1][4]),
             **{k: md(k) for k in ("dJ", "dth", "dthe", "dJtoy")},
             dOm=float(np.max([np.abs(d[1] / d[2] - 1).max() for d in dial.values()])))
    print(json.dumps(S, indent=1))
    json.dump(dict(S, log=log), open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", toy=toy, held=held(flow), lam=he[0], **R, **dial)
