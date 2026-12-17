"""Delta(J, lam) and u0(J, lam) of the toy that follows the disc (toytable.py), as each
parameter of the disc is changed at fixed actions: the fit, and families built there."""
import warnings
from multiprocessing import get_context
import numpy as np

JZ, NL, NB = (0.003, 0.02, 0.08), 33, 5
JJ = [(0.03, 1.0, a) for a in JZ]


def params(fam):
    """(Delta, Delta sinh u0) at the actions JJ"""
    from toy import Toy
    T = Toy.__new__(Toy)
    T.fam = fam
    p = np.array([T.params(np.array(j)) for j in JJ])
    return np.array([p[:, 0], p[:, 0] * np.sinh(p[:, 1])])


def built(l):
    from make_data_params import fam_of
    warnings.filterwarnings("ignore")
    return params(fam_of(l))


if __name__ == "__main__":
    from make_data_params import HP
    from toytable import TableToy
    T, e = TableToy(), np.eye(3)
    x, xb = np.linspace(-1, 1, NL), np.linspace(-1, 1, NB)
    fit = np.array([[params(T.fam(a * HP[i] * e[i])) for a in x] for i in range(3)])  # (par, x, quantity, J)
    fb = np.array([[params(T.fam(a * HP[i] * e[i])) for a in xb] for i in range(3)])
    with get_context("spawn").Pool(15) as p:
        b = np.array(p.map(built, [a * HP[i] * e[i] for i in range(3) for a in xb], chunksize=1)).reshape(3, NB, 2, 3)
    err = np.abs(fb / b - 1).max((0, 1, 3))
    print("largest relative difference: Delta %.1e, Delta sinh u0 %.1e" % tuple(err))
    r = fit.max(1) / fit.min(1)
    print("max/min over the range (par, quantity, Jz):\n", r.round(3))
    np.savez("results/lamdelta.npz", fit=fit, built=b, x=x, xb=xb, jz=JZ, HP=HP, err=err)
