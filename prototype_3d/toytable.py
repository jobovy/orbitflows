"""A Staeckel toy that follows the potential without being rebuilt.

galpy's family of one potential is a set of tables on a grid of tori: the actions
and the focal length Delta, the two libration maps (which carry the reference
curve u0), and their first partials.  Here every entry is a polynomial in
lam = ln(disc mass, scale length, scale height), fitted to families built in many
discs.  The tables at any lam are again those of one generating function
interpolated in J, so the map is canonical with Delta(J, lam) and u0(J, lam), and
the parameter term only involves their J dependence (lam is constant on an orbit).

Usage: toytable.py build N NPROC    families in N discs -> results/toytable_nodes.npz
       toytable.py fit DEG          -> results/toytable.npz
       toytable.py test             against the families built in the 32 held-out discs (make_data_params.py held)
                                    -> results/toytable_test.{json,npz}"""
import copy
import itertools
import os
import pickle
import sys
import time
import warnings
import numpy as np

TABS = [f"_{a}_{b}" for a, bs in (("A", ("tab", "dx", "dy", "dL")), ("U", ("tab", "dwE", "dsu", "dL")), ("V", ("tab", "dwE", "dsv", "dL"))) for b in bs]
WIDE = 1.1


def vec(fam):
    return np.concatenate([getattr(fam, k).ravel() for k in TABS] + [fam._Lzgrid, [fam._b, fam._GM]])


def powers(deg):
    return np.array([p for p in itertools.product(range(deg + 1), repeat=3) if sum(p) <= deg])


def basis(lam, P):
    """products of Chebyshev polynomials in lam / (half-ranges of the training cube)"""
    from make_data_params import HP
    x = np.atleast_2d(lam) / (WIDE * np.array(HP))
    T = np.stack([np.polynomial.chebyshev.chebvander(x[:, i], P.max()) for i in range(3)])
    return T[0][:, P[:, 0]] * T[1][:, P[:, 1]] * T[2][:, P[:, 2]]


class TableToy:
    """fam(lam): the family of the disc lam, from the fit"""

    def __init__(self, fn="results/toytable.npz"):
        d = np.load(fn, allow_pickle=True)
        self.C, self.P, self.idx, self.const = d["C"], d["P"], d["idx"], d["const"]
        self.tmpl = pickle.loads(d["template"].item())

    def fam(self, lam):
        from make_data_params import pot
        f = copy.copy(self.tmpl)
        v = self.const.copy()
        v[self.idx] = (basis(lam, self.P) @ self.C)[0]
        i = 0
        for k in TABS + ["_Lzgrid"]:
            s = getattr(f, k).shape
            n = int(np.prod(s))
            setattr(f, k, v[i : i + n].reshape(s).copy())
            i += n
        f._b, f._GM = float(v[-2]), float(v[-1])
        from galpy.actionAngle import actionAngleIsochroneInverse
        from galpy.potential import IsochronePotential
        f.auxiliary = IsochronePotential(amp=f._GM, b=f._b)
        f._aAIinv = actionAngleIsochroneInverse(ip=f.auxiliary)
        for k in [k for k in vars(f) if k.endswith(("_cache", "_memo"))]:
            setattr(f, k, {})
        f._rebuild_interp()
        f._potlam = pot(lam)
        return f


def aa(f, R, vR, vT, z, vz, phi):
    """(x, v) -> J = (J_R, L_z, J_z) and theta, the exact inverse of the family's
    map: Newton's method from the actions of the Staeckel approximation"""
    from galpy.actionAngle import actionAngleStaeckel
    g = actionAngleStaeckel(pot=f._potlam, delta=float(np.median(f._A_tab[..., 3])), c=True)
    a = g(R, vR, vT, z, vz)
    o = f._invert_family(R, vR, vT, z, vz, phi, np.maximum(a[0], 1e-9), np.maximum(a[2], 1e-9), maxiter=15)
    return np.array([o[0], R * vT, o[1]]), np.array(o[2:])


class LamToy:
    """the interface of toy.Toy for a family from the fit"""

    def __init__(self, fam):
        self.fam = fam

    def xv(self, J, th):
        R, vR, vT, z, vz, phi = self.fam(J[0], J[1], J[2], th[0], th[1], th[2])
        return R, vR, z, vz, phi

    def aa(self, R, pR, z, pz, phi, Lz):
        return aa(self.fam, R, pR, Lz / R, z, pz, phi)


def node(lam):
    from make_data_params import fam_of
    warnings.filterwarnings("ignore")
    try:
        return vec(fam_of(lam))
    except Exception as e:
        print(lam, e, flush=True)
        return None


def test():
    import json
    import torch
    from make_data import angles, points
    from make_data_params import HP, fam_of
    from potential import Axi3D
    from toy_canonical import symplectic_error
    h, d = torch.load("results/par_rebuilt_held.pt"), np.load("results/toytable_nodes.npz")
    J, lam, ip, E = h["J"].numpy(), h["Lz"][:, 1:].numpy(), h["ipot"].numpy(), h["Eref"].numpy()
    T, ax, th, rng = TableToy(), Axi3D(), angles(512, shift=(0.1, 0.77)), np.random.default_rng(0)
    r = {k: [] for k in ("table", "rebuilt", "dx", "ddelta", "sympl", "round", "seconds")}
    for i in range(32):
        s = np.flatnonzero(ip == i)
        t = time.time()
        f = T.fam(lam[s[0]])
        r["seconds"].append([time.time() - t])
        g = pickle.load(open(f"results/famp_{i}.pkl", "rb"))
        p = [np.array(points(q, *J[s].T, th)) for q in (f, g)]
        r["dx"].append(np.abs(p[0] - p[1])[:4].max(0))
        r["ddelta"].append(np.abs(f._A_tab[..., 3] / g._A_tab[..., 3] - 1).ravel())
        c = torch.as_tensor(np.repeat(np.column_stack([J[s, 1], lam[s]]), 512, 0))
        for q, k in zip(p, ("table", "rebuilt")):
            X, pp, _ = ax.to_flow(*(torch.as_tensor(a.copy()) for a in q), c)
            r[k].append(ax.K(X, pp, c).reshape(len(s), -1).std(1, unbiased=False).numpy() / E[s])
        y = np.array([*rng.uniform(0, 2 * np.pi, (3, 8)), *np.repeat(J[s[:2]], 4, 0).T])

        def T6(y):
            R, vR, vT, z, vz, phi = f(*y[3:], *y[:3])
            return np.array([R, phi, z, vR, y[4], vz])

        r["sympl"].append(symplectic_error(T6, y, 2e-3)[0])
        JJ, tt = aa(f, *f(*y[3:], *y[:3]))
        r["round"].append(np.r_[np.abs(JJ - y[3:]).max(0), np.abs(np.angle(np.exp(1j * (tt - y[:3])))).max(0)])
    r = {k: np.concatenate(a) for k, a in r.items()}
    S = {k: [float(np.median(a)), float(a.max())] for k, a in r.items()}
    # the cross-validated degree: rms error of the u-map tables in the held-out discs
    V = np.array([vec(pickle.load(open(f"results/famp_{i}.pkl", "rb"))) for i in range(32)])
    L, n = np.array([lam[ip == i][0] for i in range(32)]), [getattr(T.tmpl, k).size for k in TABS]
    o = sum(n[:4])
    for deg in range(2, 7):
        P = powers(deg)
        C, *_ = np.linalg.lstsq(basis(d["lam"], P), d["v"][:, o : o + n[4]], rcond=None)
        S[f"deg{deg}"] = [len(P), float((basis(L, P) @ C - V[:, o : o + n[4]]).std())]
    S["nodes"], S["deg"] = len(d["lam"]), int(T.P.max())
    # the focal length as each parameter of the disc is changed: fit, and a family built there
    jz = np.geomspace(1.2e-3, 0.095, 40)
    out = {"jz": jz}
    for i in range(3):
        for k in (-1, 0, 1):
            l = np.zeros(3)
            l[i] = k * HP[i]
            for nm, f in (("fit", T.fam(l)), ("built", fam_of(l))):
                out[f"{nm}{i}{k}"] = np.array([float(f._interp_tables(0.03, a, 1.0)["delta"]) for a in jz])
    S["ddial"] = float(max(np.abs(out[f"fit{i}{k}"] / out[f"built{i}{k}"] - 1).max() for i in range(3) for k in (-1, 0, 1)))
    print(json.dumps(S, indent=1))
    json.dump(S, open("results/toytable_test.json", "w"), indent=1)
    np.savez("results/toytable_test.npz", **r, **out)


if __name__ == "__main__":
    from make_data_params import lams
    if sys.argv[1] == "build":
        from multiprocessing import Pool
        lam, t = lams(int(sys.argv[2]), 4242, WIDE), time.time()
        with Pool(int(sys.argv[3])) as p:
            v = p.map(node, lam, chunksize=1)
        ok = [i for i, a in enumerate(v) if a is not None]
        np.savez("results/toytable_nodes.npz", lam=lam[ok], v=np.array([v[i] for i in ok]))
        print("%d families in %.0f s" % (len(ok), time.time() - t))
    elif sys.argv[1] == "test":
        warnings.filterwarnings("ignore")
        test()
    else:
        d = np.load("results/toytable_nodes.npz")
        lam, v, P = d["lam"], d["v"], powers(int(sys.argv[2]))
        idx = np.flatnonzero(v.std(0) > 0)
        C, *_ = np.linalg.lstsq(basis(lam, P), v[:, idx], rcond=None)
        fam = pickle.load(open("results/famp_0.pkl", "rb"))
        for k in [k for k in vars(fam) if k.endswith(("_cache", "_memo"))] + ["_models"]:
            setattr(fam, k, {})
        np.savez("results/toytable.npz", C=C, P=P, idx=idx, const=v[0], template=np.array(pickle.dumps(fam), dtype=object))
        r = basis(lam, P) @ C - v[:, idx]
        print("nodes %d, terms %d, entries %d, rms residual %.1e" % (len(lam), len(P), len(idx), r.std()), os.path.getsize("results/toytable.npz") / 1e6, "MB")
