"""Orbits in held-out potentials (disc mass, scale length, height) against the
conditional flow.  Usage: evaluate_params.py rebuilt|table|fixed CK OUT [grid of the refinement]"""
import json
import pickle
import sys
import time
import warnings
import numpy as np
import torch
from galpy.orbit import Orbit
from evaluate import line, tn
from make_data import angles, family
from make_data_params import pot
from refine import Refine
from potential import Axi3D
from symflow import Flow
from toy import Toy
from toytable import LamToy, TableToy
from toy_canonical import symplectic_error

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)


class PMap:
    """(J, theta) <-> (R, pR, z, pz, phi) in the potential lam:
    P_lam^-1 F P_toy tau_toy, the toy rebuilt for lam, taken from the fit in lam
    (table, see toytable.py), or fixed at lam = 0"""

    def __init__(self, kind, lam, ck=None, fam=None):
        self.ax, self.lam = Axi3D(), np.asarray(lam, float)
        self.tl = 0 * self.lam if kind == "fixed" else self.lam  # the toy's potential
        self.toy = LamToy(fam) if kind == "table" else Toy(fam if kind == "rebuilt" else family())
        self.flow = None if ck is None else Flow.load(torch.load(ck, weights_only=False)["flow"])

    def c(self, Lz, lam):
        return tn(np.column_stack([Lz, np.tile(lam, (len(Lz), 1))]))

    def forward(self, J, th, K=False):
        c, t = self.c(J[1], self.lam), self.c(J[1], self.tl)
        X, p, q = self.ax.to_flow(*(tn(a) for a in self.toy.xv(J, th)), t)
        if self.flow is not None:
            X, p, q = self.flow.apply(X, p, c, q)
        if K:
            return self.ax.K(X, p, c).numpy()
        return tuple(a.numpy() for a in self.ax.from_flow(X, p, q, c))

    def inverse(self, R, pR, z, pz, phi, Lz):
        c, t = self.c(Lz, self.lam), self.c(Lz, self.tl)
        X, p, q = self.ax.to_flow(*(tn(a) for a in (R, pR, z, pz, phi)), c)
        if self.flow is not None:
            X, p, q = self.flow.apply(X, p, c, q, inverse=True)
        return self.toy.aa(*(a.numpy() for a in self.ax.from_flow(X, p, q, t)), Lz)

    def energy(self, J, n=1024):
        th, N = angles(n), J.shape[1]
        JJ = np.repeat(J, n, 1)
        return self.forward(JJ, np.array([np.tile(th[0], N), np.zeros(n * N), np.tile(th[1], N)]), K=True).reshape(N, n).mean(1)

    def freqs(self, J, h=4e-3):
        O = []
        for i in range(3):
            s = 0
            for m, w in ((1, 2 / 3), (-1, -2 / 3), (2, -1 / 12), (-2, 1 / 12)):
                JJ = J.copy()
                JJ[i] *= 1 + m * h
                s = s + w * self.energy(JJ)
            O.append(s / (h * J[i]))
        return np.array(O)


if __name__ == "__main__":
    kind, ck, out = sys.argv[1:4]
    NG = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    h = torch.load("results/par_%s_held.pt" % ("fixed" if kind == "fixed" else "rebuilt"))
    table = TableToy() if kind == "table" else None
    t0 = time.time()
    J, lam, ip = h["J"].numpy(), h["Lz"][:, 1:].numpy(), h["ipot"].numpy()
    rng = np.random.default_rng(3)
    R = {v: dict(dJ=[], dth=[], Om=[]) for v in ("toy", "flow", "refined")}
    OK, sy, used, tr = [], [], [], []
    for i in np.unique(ip):
        s = np.flatnonzero(ip == i)[:2]
        fam = pickle.load(open(f"results/famp_{i}.pkl", "rb")) if kind == "rebuilt" else table.fam(lam[s[0]]) if kind == "table" else None
        M, M0 = PMap(kind, lam[s[0]], ck, fam), PMap(kind, lam[s[0]], None, fam)
        Jm, pts = [], []
        for k in s:
            th0 = rng.uniform(0, 2 * np.pi, (3, 1))
            x = [float(a[0]) for a in M.forward(J[k : k + 1].T, th0)]
            T = 20 * 2 * np.pi / float(h["Om"][k, 0])
            t = np.linspace(0, T, 600)
            o = Orbit([x[0], x[1], J[k, 1] / x[0], x[2], x[3], x[4]])
            o.integrate(t, pot(lam[k]), method="dop853_c", rtol=1e-12, atol=1e-12)
            g = [getattr(o, q)(t, use_physical=False) for q in ("R", "vR", "z", "vz", "phi")]
            for v, m in (("toy", M0), ("flow", M)):
                JJ, th = m.inverse(*g, np.full(600, J[k, 1]))
                Om, e = line(t, th)
                R[v]["dJ"].append((JJ / J[k][:, None]).std(1))
                R[v]["dth"].append(e.std(1))
                R[v]["Om"].append(Om)
                if v == "flow":
                    Jm.append(JJ.mean(1))
                    pts.append((k, t, JJ, th))
            used.append(k)
        OK.append(M.freqs(np.array(Jm).T).T)
        ref = Refine(M, np.array(Jm).T, NG)
        for o, (k, t, JJ, th) in enumerate(pts):
            JJ, th = ref(o, JJ, th)
            Om, e = line(t, th)
            R["refined"]["dJ"].append((JJ / J[k][:, None]).std(1))
            R["refined"]["dth"].append(e.std(1))
            R["refined"]["Om"].append(Om)
        y = np.array([*rng.uniform(0, 2 * np.pi, (3, 8)), *np.repeat(J[s], 4, 0).T])

        def T6(y):
            R_, pR, z, pz, phi = M.forward(y[3:], y[:3])
            return np.array([R_, phi, z, pR, y[4], pz])

        sy.append(symplectic_error(T6, y, 2e-3)[0])
    R = {v: {k: np.array(a) for k, a in d.items()} for v, d in R.items()}
    OK, sy = np.concatenate(OK), np.concatenate(sy)
    r = R["flow"]["Om"][:, 2] / R["flow"]["Om"][:, 0]
    near = (np.abs(r - 1) < 0.06) | (np.abs(r - 1.5) < 0.04)
    S = dict(norb=len(r), nnear=int(near.sum()), symplectic=[float(np.median(sy)), float(sy.max())],
             Om=np.median(np.abs(OK / R["flow"]["Om"] - 1), 0).tolist())
    for v in R:
        for lab, q in (("all", near | True), ("far", ~near), ("near", near)):
            S[f"{v} {lab}"] = [*np.median(R[v]["dJ"][q][:, [0, 2]], 0).tolist(), *np.median(R[v]["dth"][q], 0).tolist()]
    S["seconds"] = time.time() - t0
    print(json.dumps(S, indent=1))
    json.dump(S, open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", used=used, lam=lam[used], J=J[used], OmK=OK, sy=sy, ratio=r, near=near,
             **{f"{v}_{k}": a for v in R for k, a in R[v].items()})
