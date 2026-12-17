"""Flags for resonances, from the stored table of the refinement (refmap.py).

Close to k.Omega = 0 one harmonic of H does not average out, and H is that of a pendulum:
    H = H0(J* + k I) + 2 |H_k| cos(psi),  psi = k.theta + arg H_k,
with J* where k.Omega = 0.  With A = 2 |H_k| and M = k.(d2H0/dJ2).k,
    kappa = [sgn(M) (H0(J) - H0(J*) + A cos psi) + A] / (2 A)
is 0 at the centre of the island and 1 at its edge: kappa < 1 means trapped.  The actions
of a pendulum swing over I = +- 2 sqrt(A/|M|) sqrt(kappa) when it is trapped.
J are the actions with every OTHER harmonic removed by the refinement map.
Usage: resflag.py CK TABLE EVAL.npz OUT [NPROC]"""
import json
import sys
import time
import warnings
import numpy as np
from refmap import HI, LO, Gen, RMap, from_s, to_s

RES = {"1:1": (-2, 2), "3:2": (-3, 2), "2:1": (-4, 2)}  # Omega_z : Omega_R


class Flag:
    def __init__(self, gen, k):
        self.gen, self.k = gen, np.array([k[0], 0, k[1]], float)
        kR, kz = gen.kR.cpu().numpy(), gen.kz.cpu().numpy()
        self.j = int(np.flatnonzero((kR == k[0]) & (kz == k[1]))[0])
        self.fam = kR * k[1] == kz * k[0]  # k and its multiples
        lo, hi = from_s(LO), from_s(HI)
        self.lo, self.hi = lo, hi

    def H(self, J):
        return self._eval(J, self.gen.sp, self.j)

    def _eval(self, J, sp, j):
        s = to_s(J)
        o, B = zip(*(sp.basis(i, s[i], 0) for i in range(3)))
        r = np.arange(B[0].shape[1])
        C = sp.c[(o[0][:, None] + r)[:, :, None, None], (o[1][:, None] + r)[:, None, :, None], (o[2][:, None] + r)[:, None, None, :], j]
        return np.einsum("pabc,pa,pb,pc->p", C, *B)

    def local(self, J):
        """k.Omega / Omega_R, A and M at J"""
        O, D = self.gen.omega(to_s(J))
        return self.k @ O, O[0], 2 * np.abs(self.H(J)), np.einsum("i,j,ijn->n", self.k, self.k, D)

    def centre(self, J, nit=30):
        """I* with k.Omega(J + k I*) = 0; nan where that lies outside the table"""
        I = np.zeros(J.shape[1])
        lim = lambda I: np.clip(J + self.k[:, None] * I, self.lo[:, None], self.hi[:, None])
        for _ in range(nit):
            x, _, _, M = self.local(lim(I))
            I = I - np.clip(x / M, -0.02, 0.02)
        Js = J + self.k[:, None] * I
        x, OR, _, _ = self.local(lim(I))
        bad = (np.abs(lim(I) - Js) > 1e-12).any(0) | (np.abs(x / OR) > 1e-6)
        return np.where(bad, np.nan, I)

    def __call__(self, J, th=None):
        """kappa, and the half-width 2 sqrt(A/|M|) of the island in I; without the
        angles the smallest kappa over psi, < 1 where a torus crosses the island"""
        I = self.centre(J)
        ok, kap, w = np.isfinite(I), np.full(len(I), np.inf), np.zeros(len(I))
        if ok.any():
            J = J[:, ok]
            Js = J + self.k[:, None] * I[ok]
            _, _, A, M = self.local(Js)
            h0 = lambda j: self.gen.h0(to_s(j))[:, 0]
            r = -np.sign(M) * 2 * np.abs(self.H(J)) if th is None else 2 * np.real(self.H(J) * np.exp(1j * (self.k @ th[:, ok])))
            kap[ok] = (np.sign(M) * (h0(J) - h0(Js) + r) + A) / (2 * A)
            w[ok] = 2 * np.sqrt(A / np.abs(M))
        return kap, w

    def others(self):
        """the refinement's W without this resonance"""
        g = Gen.__new__(Gen)
        g.__dict__.update(self.gen.__dict__)
        g.cr, g.ci = g.cr.clone(), g.ci.clone()
        g.cr[:, self.fam], g.ci[:, self.fam] = 0.0, 0.0
        return g


def swing(kap):
    """half the range of I, in units of the island's half-width"""
    k = np.sqrt(np.maximum(kap, 0))
    return np.where(kap < 1, k, 0.5 * (k - np.sqrt(np.maximum(kap - 1, 0))))


_M = None


def _flow(a):
    """one orbit integrated for np radial periods, as (J, theta) of the flow's tori"""
    global _M
    import torch
    from galpy.orbit import Orbit
    from galpy.potential import MWPotential2014
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    ck, x, Lz, T, nt = a
    if _M is None:
        from evaluate import Map
        _M = Map(ck)
    t = np.linspace(0, T, nt)
    o = Orbit([x[0], x[1], Lz / x[0], x[2], x[3], x[4]])
    o.integrate(t, MWPotential2014, method="dop853_c", rtol=1e-12, atol=1e-12)
    g = [getattr(o, k)(t, use_physical=False) for k in ("R", "vR", "z", "vz", "phi")]
    return np.array(_M.inverse(*g, np.full(nt, Lz)))


def test(ck, tab, ev, out, nproc=40, nper=1000, nt=2000, per=80):
    from multiprocessing import get_context
    from evaluate import Map
    from make_data import JR, JZ, tori
    warnings.filterwarnings("ignore")
    t0, M, gen, S = time.time(), Map(ck), Gen(tab, "cuda"), {}
    F = {n: Flag(gen, k) for n, k in RES.items()}
    rng = np.random.default_rng(4)
    # share of the training box in each island (tori uniform as in training, random angles)
    J = np.array(tori(20000, 0, seed=21))
    th = rng.uniform(0, 2 * np.pi, J.shape)
    box = {}
    start = []
    for n, f in F.items():
        kap, w = f(J, th)
        box[n] = float((kap < 1).mean())
        # orbits for the test: kappa from 0 to 4
        sel = np.flatnonzero(kap < 4)
        start.append(rng.choice(sel, min(per, len(sel)), replace=False))
    print("share of the box trapped", box, "%.0f s" % (time.time() - t0), flush=True)
    lab = np.repeat(list(F), [len(s) for s in start])
    q = np.concatenate(start)
    J, th = J[:, q], th[:, q]
    x, Om = np.array(M.forward(J, th)), M.toy.freqs(J)
    with get_context("spawn").Pool(nproc) as p:
        tr = np.array(p.map(_flow, [(ck, x[:, i], J[1, i], nper * 2 * np.pi / Om[0, i], nt) for i in range(len(q))], chunksize=1))  # (n, 2, 3, nt)
    print("orbits %.0f s" % (time.time() - t0), flush=True)
    np.savez(out + "_orbits.npz", tr=tr, lab=lab, J=J)
    analyse(gen, F, tr, lab, box, ev, out, M, t0)


def analyse(gen, F, tr, lab, box, ev, out, M, t0):
    n, nt = len(tr), tr.shape[-1]
    sub = np.arange(0, nt, 20)
    r = {k: np.full(n, np.nan) for k in ("kap", "kstd", "w", "turns", "meas")}
    for nm, f in F.items():
        R = RMap(M, f.others())
        for i in np.flatnonzero(lab == nm):
            psi = np.unwrap(f.k @ tr[i, 1])
            r["turns"][i] = np.ptp(psi) / (2 * np.pi)
            J1, t1 = R.from_flow(tr[i, 0][:, sub], tr[i, 1][:, sub])
            kap, w = f(J1, t1)
            r["kap"][i], r["w"][i] = kap[0], w[0]  # from the first point alone
            r["kstd"][i] = np.ptp(kap)
            r["meas"][i] = 0.5 * np.ptp(J1[2]) / f.k[2]
    flag, trap = r["kap"] < 1, r["turns"] < 1
    D = dict(box=box, n=n)
    for nm in (*F, "all"):
        s = (lab == nm) | (nm == "all")
        pred = swing(r["kap"]) * r["w"]
        D[nm] = dict(n=int(s.sum()), trapped=int(trap[s].sum()), flagged=int(flag[s].sum()), both=int((flag & trap)[s].sum()),
                     wrong=int((flag != trap)[s].sum()), wrong_kappa=np.sort(r["kap"][s & (flag != trap)]).round(3).tolist(),
                     kappa_range=float(np.median(r["kstd"][s])), swing_err=float(np.median(np.abs(pred / r["meas"] - 1)[s])))
        print(nm, D[nm], flush=True)
    # the 64 orbits of the other tests
    d = np.load(ev)
    from evaluate import tn  # noqa
    K = []
    for nm, f in F.items():
        R = RMap(M, f.others())
        x = d["orb"][:, :, 0].T
        j, t = M.inverse(*x, d["J"][1])
        K.append(f(*R.from_flow(j, t))[0])
    r["kap64"] = np.array(K)
    D["seconds"] = time.time() - t0
    json.dump(D, open(out + ".json", "w"), indent=1)
    np.savez(out + ".npz", lab=lab, **r)


if __name__ == "__main__":
    test(*sys.argv[1:5], *(int(a) for a in sys.argv[5:]))
