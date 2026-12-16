"""Toy tori for MWPotential2014 from galpy's actionAngleStaeckelInverse family
(delta='fit', u0='torus'): training and held-out sets of phase-space points."""
import pickle
import sys
import time
import numpy as np
import torch
from galpy.potential import MWPotential2014
from galpy.actionAngle import actionAngleStaeckelInverse
from potential import Axi3D

LZ, JR, JZ = (0.5, 1.6), (1e-3, 0.15), (1e-3, 0.10)  # training box (R0 v0 = 1760 kpc km/s)
FAM = dict(delta="fit", u0="torus", setup_interp=True, Rmin=0.3, Rmax=2.2, Rinf=5.0,
           nE=21, nLz=17, nI3=17, mm_npt=64, progressbar=False)


def family(fn="results/family.pkl"):
    try:
        return pickle.load(open(fn, "rb"))
    except FileNotFoundError:
        t = time.time()
        fam = actionAngleStaeckelInverse(pot=MWPotential2014, **FAM)
        print("family built in %.0f s" % (time.time() - t))
        pickle.dump(fam, open(fn, "wb"))
        return fam


def tori(n, offset, seed=None):
    """actions: uniform in ln Lz and in sqrt(J_R), sqrt(J_z); a grid of cell
    edges (offset=0) or a scrambled Sobol set (seed given)"""
    if seed is None:
        x = [np.linspace(0, 1, k) for k in n]
        x = np.stack([a.ravel() for a in np.meshgrid(*x, indexing="ij")], 1)
    else:
        x = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed).draw(n).double().numpy()
    f = lambda u, b: (np.sqrt(b[0]) + u * (np.sqrt(b[1]) - np.sqrt(b[0]))) ** 2
    return f(x[:, 1], JR), LZ[0] * (LZ[1] / LZ[0]) ** x[:, 0], f(x[:, 2], JZ)


GEN = {64: 19, 128: 47, 144: 55, 256: 75, 512: 149, 1024: 275, 2048: 789}  # lattice generators


def angles(n, shift=(0.5, 0.5), half=True):
    """rank-1 lattice on the (theta_R, theta_z) torus; with half=True theta_z
    only covers [0, pi): the flow and the toy are exactly mirror symmetric"""
    a = GEN[n]
    i = np.arange(n)
    th = 2 * np.pi * np.stack([((i + shift[0]) / n) % 1, (i * a / n + shift[1] / n) % 1])
    return (th * [[1], [0.5]]) if half else th


def points(fam, jr, lz, jz, th):
    N, M = len(jr), th.shape[1]
    r = lambda a: np.repeat(a, M)
    t = [np.tile(a, N) for a in th]
    R, vR, vT, z, vz, phi = fam(r(jr), r(lz), r(jz), t[0], 0 * t[0], t[1])
    return R, vR, z, vz, phi


def dataset(fam, jr, lz, jz, th):
    ax = Axi3D()
    R, vR, z, vz, phi = points(fam, jr, lz, jz, th)
    Lz = torch.as_tensor(np.repeat(lz, th.shape[1]))
    X, p, q = ax.to_flow(*(torch.as_tensor(a) for a in (R, vR, z, vz, phi)), Lz)
    K = ax.K(X, p, Lz).reshape(len(jr), -1)
    Rg = ax.circ(torch.as_tensor(lz))[0]
    Ec = 0.5 * (torch.as_tensor(lz) / Rg) ** 2 + ax.mw(Rg, 0 * Rg)[0]
    return dict(X=X, p=p, phi=q, Lz=Lz, Eref=K.mean(1) - Ec, Ec=Ec, K0=K,
                J=torch.as_tensor(np.stack([jr, lz, jz], 1)), Nth=th.shape[1])


if __name__ == "__main__":
    fam = family()
    tr = tori(int(sys.argv[1]), 0, seed=11)
    d = dataset(fam, *tr, angles(int(sys.argv[2])))
    small = {k: d[k].clone() for k in ("X", "p", "Lz", "Eref", "J")}
    small["Lz"] = torch.as_tensor(tr[1].copy())  # per torus
    small["Om"] = torch.as_tensor(np.array(fam.Freqs(*tr))[[0, 2]].T.copy())  # Om_R, Om_z of the toy
    torch.save(dict(small, Nth=d["Nth"], gen=GEN[d["Nth"]]), sys.argv[3])
    h = dataset(fam, *tori(128, 0, seed=99), angles(512, shift=(0.1, 0.77)))
    torch.save(h, "results/heldout.pt")
    for n, e in (("train", d), ("held-out", h)):
        s = e["K0"].std(1, unbiased=False) / e["Eref"]
        print(n, e["X"].shape, "toy rms dH/(E-Ec): median %.2e mean %.2e max %.2e" % (s.median(), s.mean(), s.max()))
        print("  |X| max", e["X"].abs().amax(0).numpy(), "|p| max", e["p"].abs().amax(0).numpy(),
              "rms", e["X"].std(0).numpy(), e["p"].std(0).numpy())
