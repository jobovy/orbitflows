"""Does a canonical refinement after the flow pay?  First-order test, no training.

On the flow's tori H = H0(J) + sum_k H_k(J) exp(i k.theta).  With
W = sum_k H_k exp(i k.theta) / (i k.Omega), leaving out |k.Omega| < cut Omega_R,
    J' = J + dW/dtheta,   theta' = theta - dW/dJ
is constant / uniform to first order in H_k.  W is taken on the torus of the
orbit's mean action; dW/dJ is by central differences between tori.
Usage: refine.py CK|toy EVAL.npz OUT [N [cut]]   (toy: no flow at all)"""
import json
import sys
import warnings
import numpy as np
from evaluate import Map, line, tn

warnings.filterwarnings("ignore")


def residual(M, J, N):
    """K on the N x N grid of (theta_R, theta_z) of each torus of J (3, n)"""
    g = 2 * np.pi * np.arange(N) / N
    a, b = (x.ravel() for x in np.meshgrid(g, g, indexing="ij"))
    n = J.shape[1]
    JJ = np.repeat(J, N * N, 1)
    th = np.array([np.tile(a, n), np.zeros(n * N * N), np.tile(b, n)])
    if hasattr(M, "lam"):  # evaluate_params.PMap
        return M.forward(JJ, th, K=True).reshape(n, N, N)
    R, pR, z, pz, phi = M.toy.xv(JJ, th)
    L = tn(JJ[1])
    X, p, q = M.ax.to_flow(*(tn(x) for x in (R, pR, z, pz, phi)), L)
    if M.flow is not None:
        X, p, _ = M.flow.apply(X, p, L, q)
    return M.ax.K(X, p, L).numpy().reshape(n, N, N)


def Wk(M, J, Om, N, cut):
    """coefficients of W on the tori J with frequencies Om (3, n)"""
    H = np.fft.fft2(residual(M, J, N)) / N**2
    k = np.fft.fftfreq(N, 1 / N)
    kR, kz = np.meshgrid(k, k, indexing="ij")
    d = kR * Om[0][:, None, None] + kz * Om[2][:, None, None]
    ok = (np.abs(d) > cut * Om[0][:, None, None]) & (np.abs(kR) < N / 2) & (np.abs(kz) < N / 2)
    return np.where(ok, H / (1j * np.where(ok, d, 1)), 0), kR, kz


class Refine:
    """W and dW/dJ on the tori J (3, n) of the map M"""

    def __init__(self, M, J, N=128, cut=0.05, h=2e-3):
        self.W, self.kR, self.kz = Wk(M, J, M.freqs(J), N, cut)
        self.dW = []
        for i in range(3):
            w = []
            for s in (1, -1):
                JJ = J.copy()
                JJ[i] *= 1 + s * h
                w.append(Wk(M, JJ, M.freqs(JJ), N, cut)[0])
            self.dW.append((w[0] - w[1]) / (2 * h * J[i])[:, None, None])

    def __call__(self, o, JJ, th):
        """refined actions and angles of the points (JJ, th) near torus o"""
        kR, kz, W = self.kR, self.kz, self.W[o]
        eR, ez = np.exp(1j * np.outer(th[0], kR[:, 0])), np.exp(1j * np.outer(th[2], kz[0]))
        f = lambda c: np.einsum("ti,ij,tj->t", eR, c, ez, optimize=True).real
        return (JJ + np.array([f(1j * kR * W), 0 * th[0], f(1j * kz * W)]),
                th - np.array([f(d[o]) for d in self.dW]))


if __name__ == "__main__":
    ck, ev, out = sys.argv[1:4]
    N, cut = int(sys.argv[4]) if len(sys.argv) > 4 else 64, float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    M, d = Map(None if ck == "toy" else ck), np.load(ev)
    J, orb, t = d["toy_Jm" if ck == "toy" else "full_Jm"].T, d["orb"], d["t"]
    n, ref = J.shape[1], Refine(M, J, N, cut)
    r = d["full_Om"][:, 2] / d["full_Om"][:, 0]
    near = (np.abs(r - 1) < 0.06) | (np.abs(r - 1.5) < 0.04)
    S = {v: [] for v in ("before", "refined")}
    for o in range(n):
        R, vR, z, vz, ph = orb[o]
        JJ, th = M.inverse(R, vR, z, vz, ph, np.full(len(R), d["J"][1, o]))
        J2, t2 = ref(o, JJ, th)
        for v, a, b in (("before", JJ, th), ("refined", J2, t2)):
            S[v].append([*(a / J[:, o : o + 1]).std(1)[[0, 2]], *line(t[o], b)[1].std(1)])
    S = {v: np.array(a) for v, a in S.items()}
    D = {}
    print("N %d cut %g; medians: dJR dJz dthR dthphi dthz" % (N, cut))
    for lab, s in (("all", near | True), ("far", ~near), ("near", near)):
        for v in S:
            D[f"{v} {lab}"] = np.median(S[v][s], 0).tolist()
            print("%-8s %-5s" % (v, lab), " ".join("%.1e" % x for x in D[f"{v} {lab}"]), flush=True)
    json.dump(D, open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", ratio=r, near=near, **S)
