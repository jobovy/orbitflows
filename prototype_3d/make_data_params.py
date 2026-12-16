"""Tori for a flow that depends on the disc's mass, scale length and height.

Two toys for the same actions, angles and potentials lam:
  rebuilt  a Staeckel family built for each potential
  fixed    the one family of MWPotential2014, for all potentials: its points in
           the dimensionless (X, p) are used as they are, so that the map is
           P_lam^-1 F P_0 tau_0 and galpy is not called when lam changes
Usage: make_data_params.py train|held NPOT NT NPROC   (NT tori per potential; both toys)
       make_data_params.py free N                     (fixed toy, N tori, each its own potential)
Training potentials come from a cube 10% wider than HP, so that its faces are covered."""
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool
import numpy as np
import torch
from galpy.potential import MWPotential2014, MiyamotoNagaiPotential
from galpy.actionAngle import actionAngleStaeckelInverse
from make_data import FAM, GEN, angles, dataset, family, points, tori
from potential import Axi3D

HP = (0.35, 0.35, 0.5)  # half-ranges of ln(mass), ln(scale length), ln(scale height)

def pot(lam):
    b, d, h = [MWPotential2014[i] for i in range(3)]
    m, a, s = np.exp(lam)
    return b + MiyamotoNagaiPotential(amp=d._amp * m, a=d._a * a, b=d._b * s) + h


def lams(n, seed, wide=1.0):
    u = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed).draw(n).double().numpy()
    return (2 * u - 1) * HP * np.float64(wide)


def fam_of(lam):
    k = dict(FAM, nE=13, nLz=11, nI3=11, mm_npt=32)
    return actionAngleStaeckelInverse(pot=pot(lam), **k)


def one(a):
    """points of NT tori of the family of one potential, and its frequencies"""
    i, lam, J, th, keep = a  # J (3, NT)
    warnings.filterwarnings("ignore")
    fam = fam_of(lam)
    if keep:
        pickle.dump(fam, open(f"results/famp_{i}.pkl", "wb"))
    return np.array(points(fam, *J, th)), np.array(fam.Freqs(*J))[[0, 2]]


def build(npot, NT, seed, nth, shift, nproc, keep):
    lam = lams(npot, seed, 1.0 if keep else 1.1)
    J = np.array(tori(npot * NT, 0, seed=seed + 1))
    J = J[:, np.random.default_rng(seed).permutation(npot * NT)]
    th = angles(nth, shift=shift)
    t = time.time()
    with Pool(nproc) as p:
        o = p.map(one, [(i, lam[i], J[:, i * NT : (i + 1) * NT], th, keep) for i in range(npot)], chunksize=1)
    print("%d families in %.0f s" % (npot, time.time() - t), flush=True)
    R, vR, z, vz, phi = np.concatenate([a[0] for a in o], 1)
    Om = torch.as_tensor(np.concatenate([a[1] for a in o], 1).T.copy())
    r = lambda x: torch.as_tensor(np.repeat(x, nth, 0))
    L = torch.as_tensor(np.column_stack([J[1], np.repeat(lam, NT, 0)]))
    c = r(L.numpy())
    ax = Axi3D()
    Rg = ax.circ(L[:, 0], L[:, 1:])[0]
    Ec = 0.5 * (L[:, 0] / Rg) ** 2 + ax.mw(Rg, 0 * Rg, L[:, 1:])[0]
    X1, p1, _ = ax.to_flow(*(torch.as_tensor(a.copy()) for a in (R, vR, z, vz, phi)), c)
    d0 = dataset(family(), *J, th)
    out = {}
    for n, X, p in (("rebuilt", X1, p1), ("fixed", d0["X"], d0["p"])):
        K = ax.K(X, p, c).reshape(len(L), nth)
        E = ax.K(X1, p1, c).reshape(len(L), nth).mean(1) - Ec  # the same scale for both
        s = K.std(1, unbiased=False) / E
        ok = torch.isfinite(s)
        print("%-8s bad tori %d, toy rms dH/(E-Ec): median %.2e mean %.2e max %.2e"
              % (n, (~ok).sum(), s[ok].median(), s[ok].mean(), s[ok].max()), flush=True)
        k = ok.repeat_interleave(nth)
        out[n] = dict(X=X[k].clone(), p=p[k].clone(), Lz=L[ok], Eref=E[ok], J=torch.as_tensor(J.T.copy())[ok], Om=Om[ok], Nth=nth, gen=GEN[nth],
                      toy=s[ok], ipot=torch.arange(npot).repeat_interleave(NT)[ok])
    return out


def free(n, seed, nth, shift):
    """the fixed toy, with a potential of its own for every torus"""
    lam, J, th = lams(n, seed, 1.1), np.array(tori(n, 0, seed=seed + 1)), angles(nth, shift=shift)
    J = J[:, np.random.default_rng(seed).permutation(n)]
    d, ax = dataset(family(), *J, th), Axi3D()
    L = torch.as_tensor(np.column_stack([J[1], lam]))
    Rg = ax.circ(L[:, 0], L[:, 1:])[0]
    Ec = 0.5 * (L[:, 0] / Rg) ** 2 + ax.mw(Rg, 0 * Rg, L[:, 1:])[0]
    K = ax.K(d["X"], d["p"], L.repeat_interleave(nth, 0)).reshape(n, nth)
    E = K.mean(1) - Ec
    s = K.std(1, unbiased=False) / E
    print("free: toy rms dH/(E-Ec): median %.2e max %.2e" % (s.median(), s.max()))
    return dict(X=d["X"], p=d["p"], Lz=L, Eref=E, J=torch.as_tensor(J.T.copy()), toy=s, Nth=nth, gen=GEN[nth],
                Om=torch.as_tensor(np.array(family().Freqs(*J))[[0, 2]].T.copy()))


if __name__ == "__main__":
    if sys.argv[1] == "free":
        torch.save(free(int(sys.argv[2]), 77, 256, (0.5, 0.5)), "results/par_fixed_train.pt")
    else:
        tag, (n, nt, npr) = sys.argv[1], (int(a) for a in sys.argv[2:5])
        o = build(n, nt, *((505, 512, (0.1, 0.77)) if tag == "held" else (21, 256, (0.5, 0.5))), npr, tag == "held")
        for k, d in o.items():
            if tag == "held" or k == "rebuilt":
                torch.save(d, f"results/par_{k}_{tag}.pt")
