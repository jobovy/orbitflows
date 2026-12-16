"""End-to-end test of the 6D map T = P^-1 F P tau and of its inverse on orbits
integrated in MWPotential2014.

Variants read from the SAME trained flow:
  toy     no flow: tau^-1 alone
  full    flow + azimuth lift + parameter term   (the canonical map)
  nolift  the flow does not shift phi
  frozen  the toy angles without dS/dlam dlam/dJ"""
import json
import sys
import time
import warnings
import numpy as np
import torch
from galpy.orbit import Orbit
from galpy.potential import MWPotential2014
from make_data import angles, dataset, family, tori
from potential import Axi3D
from symflow import Flow
from toy import Toy
from toy_canonical import symplectic_error

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
tn = lambda a: torch.as_tensor(np.array(a, dtype=float))
wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi


class Map:
    """(J, theta) <-> (R, pR, z, pz, phi, Lz), everything in numpy"""

    def __init__(self, ck=None, fam=None):
        self.toy, self.ax = Toy(fam or family()), Axi3D()
        self.flow = None if ck is None else Flow.load(torch.load(ck, weights_only=False)["flow"])

    def _F(self, R, pR, z, pz, phi, Lz, inverse, lift=True):
        if self.flow is None:
            return R, pR, z, pz, phi
        L = tn(Lz)
        X, p, q = self.ax.to_flow(*(tn(a) for a in (R, pR, z, pz, phi)), L)
        X, p, q = self.flow.apply(X, p, L, q, inverse=inverse)
        R, pR, z, pz, q = (a.numpy() for a in self.ax.from_flow(X, p, q, L))
        return R, pR, z, pz, (q if lift else np.asarray(phi))

    def forward(self, J, th, lift=True):
        return self._F(*self.toy.xv(J, th), J[1], False, lift)

    def to_toy(self, R, pR, z, pz, phi, Lz, lift=True):
        return self._F(R, pR, z, pz, phi, Lz, True, lift)

    def inverse(self, R, pR, z, pz, phi, Lz, lift=True):
        return self.toy.aa(*self.to_toy(R, pR, z, pz, phi, Lz, lift), Lz)

    def energy(self, J, n=1024):
        """<K>(J), the torus-mean energy"""
        d = dataset(self.toy.fam, *J, angles(n))
        X, p = d["X"], d["p"]
        if self.flow is not None:
            X, p, _ = self.flow.apply(X, p, d["Lz"])
        return self.ax.K(X, p, d["Lz"]).reshape(J.shape[1], -1).mean(1).numpy()

    def freqs(self, J, h=4e-3):
        """Omega = d<K>/dJ by 4th-order differences"""
        O = []
        for i in range(3):
            s = 0
            for m, c in ((1, 2 / 3), (-1, -2 / 3), (2, -1 / 12), (-2, 1 / 12)):
                JJ = J.copy()
                JJ[i] *= 1 + m * h
                s = s + c * self.energy(JJ)
            O.append(s / (h * J[i]))
        return np.array(O)


def orbits(M, J, th0, nper=20, nt=600):
    """orbits started on the model's tori, over nper radial periods"""
    R, pR, z, pz, phi = M.forward(J, th0)
    Om = M.toy.freqs(J)
    T = nper * 2 * np.pi / Om[0]
    out = []
    for i in range(J.shape[1]):
        t = np.linspace(0, T[i], nt)
        o = Orbit([R[i], pR[i], J[1, i] / R[i], z[i], pz[i], phi[i]])
        o.integrate(t, MWPotential2014, method="dop853_c", rtol=1e-12, atol=1e-12)
        g = [getattr(o, k)(t, use_physical=False) for k in ("R", "vR", "z", "vz", "phi")]
        out.append((t, *g))
    return out


def line(t, th):
    """slope and residual of the unwrapped angles (3, nt) about a straight line"""
    th = np.unwrap(th, axis=1)
    A = np.stack([t, np.ones_like(t)], 1)
    c = np.linalg.lstsq(A, th.T, rcond=None)[0]
    return c[0], th - (A @ c).T


if __name__ == "__main__":
    ck, out, no = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 64
    t0 = time.time()
    M, M0 = Map(ck), Map()
    J = np.array(tori(no, 0, seed=2026))
    rng = np.random.default_rng(1)
    th0 = rng.uniform(0, 2 * np.pi, (3, no))
    orb = orbits(M, J, th0)
    var = ("toy", "full", "nolift", "frozen")
    R = {v: dict(dJ=[], dth=[], Om=[], Jm=[]) for v in var}
    tr, t00 = {v: [] for v in var}, time.time()
    for i, (t, r, pr, z, pz, ph) in enumerate(orb):
        Lz = np.full(len(t), J[1, i])
        w = M.to_toy(r, pr, z, pz, ph, Lz)
        wn = M.to_toy(r, pr, z, pz, ph, Lz, lift=False)
        res = dict(toy=M0.inverse(r, pr, z, pz, ph, Lz), full=M.toy.aa(*w, Lz),
                   nolift=M.toy.aa(*wn, Lz), frozen=M.toy.frozen(J[:, i], *w, Lz))
        for v, (JJ, th) in res.items():
            Om, e = line(t, th)
            R[v]["dJ"].append((JJ / J[:, i : i + 1]).std(1))
            R[v]["Jm"].append(JJ.mean(1))
            R[v]["dth"].append([e.std(1), np.abs(e).max(1)])
            R[v]["Om"].append(Om)
            tr[v].append(e)
    print("inverse maps %.0f s" % (time.time() - t00))
    R = {v: {k: np.array(a) for k, a in d.items()} for v, d in R.items()}
    # frequencies at the mean actions that each map gives the orbit: d<K>/dJ
    # with and without the flow, and the toy family's own
    OmK, Om0 = M.freqs(R["full"]["Jm"].T).T, M0.freqs(R["toy"]["Jm"].T).T
    Omt = M.toy.freqs(R["toy"]["Jm"].T).T

    # canonicity of the whole map in 6D
    n = 200
    y = np.array([*rng.uniform(0, 2 * np.pi, (3, n)), *tori(n, 0, seed=5)])

    def T(lift):
        def f(y):
            R, pR, z, pz, phi = M.forward(y[3:], y[:3], lift)
            return np.array([R, phi, z, pR, y[4], pz])
        return f

    sy = {k: symplectic_error(T(l), y, 2e-3)[0] for k, l in (("full", True), ("nolift", False))}
    # round trip
    x = M.forward(y[3:], y[:3])
    Jb, tb = M.inverse(*x, y[4])
    rt = np.abs(Jb / y[3:] - 1).max(0), np.abs(wrap(tb - y[:3])).max(0)

    # vs the orbit's measured frequency (from the full map's slope, 20 periods)
    q = lambda a: [float(np.median(a)), float(np.quantile(a, 0.9)), float(np.max(a))]
    S = {}
    for v in var:
        S[v] = dict(dJR=q(R[v]["dJ"][:, 0]), dJz=q(R[v]["dJ"][:, 2]),
                    **{"dth" + k: q(R[v]["dth"][:, 0, i]) for i, k in enumerate(("R", "phi", "z"))})
    Oo = R["full"]["Om"]
    S["Omega"] = {"toy family": [q(np.abs(Omt[:, i] / Oo[:, i] - 1)) for i in range(3)],
                  "d<K>/dJ toy tori": [q(np.abs(Om0[:, i] / Oo[:, i] - 1)) for i in range(3)],
                  "d<K>/dJ flow": [q(np.abs(OmK[:, i] / Oo[:, i] - 1)) for i in range(3)]}
    S["symplectic"] = {k: q(v) for k, v in sy.items()}
    S["roundtrip"] = dict(J=q(rt[0]), theta=q(rt[1]))
    S["seconds"] = time.time() - t0
    print(json.dumps(S, indent=1))
    json.dump(S, open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", J=J, OmK=OmK, Om0=Om0, Omt=Omt, sy_full=sy["full"], sy_nolift=sy["nolift"],
             t=np.array([o[0] for o in orb]), orb=np.array([o[1:] for o in orb]),
             **{f"{v}_{k}": a for v in var for k, a in R[v].items()},
             **{f"{v}_e": np.array(tr[v]) for v in var})
