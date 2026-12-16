"""1D test of the parameter term of the angle.

Target: vertical MWPotential2014 at R = 1.  Toy: harmonic oscillator with
omega(J) = the true vertical frequency.  The ellipse angle theta_e of

    z = sqrt(2J/w) cos theta_e,   v = -sqrt(2Jw) sin theta_e

is dS/dJ at fixed w; the conjugate angle has the extra dS/dw dw/dJ:
    theta = theta_e - (kappa/2) sin 2 theta_e,  kappa = dln w/dln J.
The flow is trained on the energy alone; the same trained flow is then read
with and without the term."""
import json
import sys
import time
import numpy as np
import torch
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from symflow import LM, Flow
from potential import Vertical1D

out = sys.argv[1]
L, W, NJ, Nth, tmax = int(sys.argv[2]), int(sys.argv[3]), 64, 128, float(sys.argv[4])
toyname = sys.argv[5] if len(sys.argv) > 5 else "omegaJ"
frames = sys.argv[6] if len(sys.argv) > 6 else "rotated"
tg = Vertical1D()


def phi(z):
    z = torch.as_tensor(np.atleast_1d(z), dtype=torch.float64)
    return tg.K(z[:, None], 0 * z[:, None]).numpy()


# true J(zmax), Omega(zmax) by quadrature in the anomaly z = zm sin(x)
xg, wg = np.polynomial.legendre.leggauss(200)
xg, wg = 0.25 * np.pi * (xg + 1), 0.25 * np.pi * wg


xs, ws = np.polynomial.legendre.leggauss(24)
xs, ws = 0.5 * (xs + 1), 0.5 * ws


def force(z):
    z = torch.as_tensor(np.ravel(z))[:, None]
    return tg.K(z, 0 * z, grad=True)[1][:, 0].numpy()


def JOm(zm):
    # Phi(zm) - Phi(z) as the integral of the force: no cancellation
    z = zm * np.sin(xg)
    d = (zm - z)[:, None]
    dP = (d * force(z[:, None] + d * xs).reshape(len(z), -1)) @ ws
    E, v = phi(zm)[0], np.sqrt(2 * dP)
    c = zm * np.cos(xg)
    return 2 / np.pi * np.sum(wg * v * c), np.pi / 2 / np.sum(wg * c / v), E


zms = np.geomspace(5e-4, 0.7, 220)
tab = np.array([JOm(z) for z in zms])
lnw = CubicSpline(np.log(tab[:, 0]), np.log(tab[:, 1]))
kappa = lnw.derivative()
zJ = CubicSpline(np.log(tab[:, 0]), np.log(zms))
nu0 = tab[0, 1]


def wk(J):
    if toyname == "fixed":
        return nu0 + 0 * J, 0 * J
    return np.exp(lnw(np.log(J))), kappa(np.log(J))


def toy(the, J):
    w, _ = wk(J)
    return np.sqrt(2 * J / w) * np.cos(the), -np.sqrt(2 * J * w) * np.sin(the)


def toy_inverse(z, v):
    """J (by Newton in ln J; explicit at fixed omega) and the ellipse angle"""
    J = 0.5 * (v**2 / nu0 + nu0 * z**2)
    for _ in range(60):
        w, k = wk(J)
        F = 0.5 * (v**2 / w + w * z**2)
        dF = 0.5 * k * (w * z**2 - v**2 / w)  # dF/dlnJ
        lJ = np.log(J) - (J - F) / (J - dF)
        done = np.max(np.abs(lJ - np.log(J))) < 1e-15
        J = np.exp(lJ)
        if done:
            break
    w, _ = wk(J)
    return J, np.arctan2(-v / np.sqrt(w), z * np.sqrt(w)) % (2 * np.pi)


# training set: zmax from 8 pc to 4 kpc, uniform in asinh(zmax / 0.03)
zt = 0.03 * np.sinh(np.linspace(np.arcsinh(1e-3 / 0.03), np.arcsinh(0.5 / 0.03), NJ))
Jt = np.array([JOm(z)[0] for z in zt])
the = 2 * np.pi * (np.arange(Nth) + 0.5) / Nth


def data(J, the):
    JJ, TT = np.repeat(J, len(the)), np.tile(the, len(J))
    z, v = toy(TT, JJ)
    t = lambda x: torch.as_tensor(x)[:, None]
    return t(z), t(v), torch.ones(len(z))


X, p, Lz = data(Jt, the)
Eref = torch.as_tensor(nu0 * Jt)
flow = Flow(L, W, 1, [nu0], [(2.0, 60.0)], cond=False, seed=0, frames=frames)
lm = LM(flow, X, p, Lz, Eref, Nth, tg)
Jh = np.sqrt(Jt[1:] * Jt[:-1])
Xh, ph, Lh = data(Jh, 2 * np.pi * (np.arange(512) + 0.25) / 512)


def held(fl):
    K = tg.K(*fl.apply(Xh, ph, Lh)[:2]).reshape(len(Jh), -1)
    return ((K - K.mean(1, keepdim=True)).abs().mean(1) / K.mean(1)).numpy()


t0, log = time.time(), []
with torch.no_grad():
    log.append((0, 0.0, float(held(flow).mean())))
    print("toy: held-out <|dH|>/E", log[0][2], flush=True)
    it = 0
    while time.time() - t0 < tmax:
        it += 1
        L1, ok = lm.step()
        if it % 20 == 0 or not ok:
            log.append((it, time.time() - t0, float(held(flow).mean())))
            print(it, "%.0fs" % (time.time() - t0), "loss^.5 %.3e held %.3e lam %.1e"
                  % (L1**0.5, log[-1][2], lm.lam), flush=True)
        if not ok:
            if lm.lam > 1e3:
                break

    # integrate one orbit per held-out torus in the true potential and read the
    # model's action and angle along it, with and without the parameter term
    from scipy.integrate import solve_ivp
    Je = Jh[::3]
    F = lambda z: tg.K(torch.as_tensor(np.atleast_1d(z))[:, None], torch.zeros(1, 1), grad=True)[1].item()
    res = {k: [] for k in ("J", "zmax", "t", "Jt", "the", "thc", "thtrue", "Omega")}
    for J in Je:
        zm = float(np.exp(zJ(np.log(J))))
        Jtrue, Om, E = JOm(zm)
        t = np.linspace(0, 2 * np.pi / Om, 400, endpoint=False)
        s = solve_ivp(lambda t, y: [y[1], -F(y[0])], (0, t[-1]), [zm, 0.0], t_eval=t,
                      method="DOP853", rtol=1e-12, atol=1e-14)
        tt = lambda x: torch.as_tensor(x.copy())[:, None]
        z, v, _ = flow.apply(tt(s.y[0]), tt(s.y[1]), torch.ones(len(t)), inverse=True)
        Jm, te = toy_inverse(z[:, 0].numpy(), v[:, 0].numpy())
        _, k = wk(Jm)
        for a, b in zip(res, (Jtrue, zm, t, Jm, te, te - 0.5 * k * np.sin(2 * te), Om * t, Om)):
            res[a].append(b)
res = {k: np.array(v) for k, v in res.items()}


def offset(th):
    """departure from uniform rotation at the true frequency, torus constant removed"""
    d = np.angle(np.exp(1j * (th - res["thtrue"])))
    return d - d.mean(1, keepdims=True)


r_e, r_c = offset(res["the"]), offset(res["thc"])
# canonicity: Poisson bracket {z, v} of the full map by 8th-order differences
def bracket(corr, J, n=64):
    tc = 2 * np.pi * (np.arange(n) + 0.5) / n

    def T(th, J):
        _, k = wk(J)
        te = th.copy()
        if corr:
            for _ in range(100):
                te = th + 0.5 * k * np.sin(2 * te)
        z, v = toy(te, J)
        with torch.no_grad():
            a, b, _ = flow.apply(torch.as_tensor(z)[:, None], torch.as_tensor(v)[:, None], torch.ones(n))
        return np.stack([a[:, 0].numpy(), b[:, 0].numpy()])
    co = [(1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280)]
    JJ = J + 0 * tc
    dt = sum(c * (T(tc + m * 2e-3, JJ) - T(tc - m * 2e-3, JJ)) for m, c in co) / 2e-3
    dJ = sum(c * (T(tc, JJ * (1 + m * 2e-3)) - T(tc, JJ * (1 - m * 2e-3))) for m, c in co) / (2e-3 * J)
    return dt[0] * dJ[1] - dt[1] * dJ[0]


br = np.array([[np.abs(bracket(c, J) - 1).max() for c in (False, True)] for J in Je])
sc = np.mean(np.abs(res["Jt"] / res["J"][:, None] - 1), 1)
summ = dict(L=L, W=W, P=flow.P, toy=toyname, frames=frames, iters=it, held0=log[0][2], held=log[-1][2],
            J_median=float(np.median(sc)), th_rms_uncorr=float(np.median(r_e.std(1))), th_max_uncorr=float(np.abs(r_e).max()),
            th_rms_corr=float(np.median(r_c.std(1))), th_max_corr=float(np.abs(r_c).max()),
            bracket_uncorr=float(br[:, 0].max()), bracket_corr=float(br[:, 1].max()))
print(json.dumps(summ, indent=1))
np.savez(out + ".npz", log=np.array(log), r_e=r_e, r_c=r_c, br=br, kap=wk(res["J"])[1], Jh=Jh,
         held=held(flow), held_zmax=np.exp(zJ(np.log(Jh))), **res)
json.dump(summ, open(out + ".json", "w"), indent=1)
torch.save(flow.state(), out + ".pt")
