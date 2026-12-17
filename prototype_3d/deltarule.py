"""What the orbit-dependent focal length and reference curve of the toy do: Delta and u0
over the tori, and the energy error of the toy with a single Delta or a single u0."""
import sys
import time
import warnings
from multiprocessing import get_context
import numpy as np

JZ0, JR0, LZ0 = np.geomspace(1e-3, 0.1, 25), (0.005, 0.03, 0.1), (0.6, 1.0, 1.5)
CASES = {"fit, torus": ("fit", "torus"), "0.4, torus": (0.4, "torus"), "0.5, torus": (0.5, "torus"), "0.6, torus": (0.6, "torus"),
         "0.5, planar": (0.5, "planar"), "fit, planar": ("fit", "planar"), "0.4, one": (0.4, None), "0.5, one": (0.5, None), "0.6, one": (0.6, None)}


def spread(a):
    from galpy.actionAngle import actionAngleStaeckelInverse
    from galpy.potential import MWPotential2014
    from make_data import FAM, angles, dataset, tori
    warnings.filterwarnings("ignore")
    k, (d, u) = a
    t = time.time()
    try:
        kw = dict(FAM, delta=d, u0=u)
        if u is None:  # one reference curve for all tori: through the Sun's circle
            kw["u0"] = float(np.arcsinh(1 / d))
        h = dataset(actionAngleStaeckelInverse(pot=MWPotential2014, **kw), *tori(128, 0, seed=99), angles(512, shift=(0.1, 0.77)))
        s = (h["K0"].std(1, unbiased=False) / h["Eref"]).numpy()
    except Exception as e:
        print(k, "failed:", repr(e)[:300], flush=True)
        return k, np.full(128, np.nan)
    print("%-12s median %.2e 90%% %.2e max %.2e  %.0f s" % (k, *np.quantile(s, (0.5, 0.9, 1)), time.time() - t), flush=True)
    return k, s


if __name__ == "__main__":
    from evaluate import Map
    T = Map().toy
    P = np.array([[[T.params(np.array([jr, lz, jz])) for jz in JZ0] for jr in JR0] for lz in LZ0])
    from make_data import tori
    D = np.array([T.delta(j) for j in np.array(tori(1000, 0, seed=3)).T])
    with get_context("spawn").Pool(9) as p:
        r = dict(p.imap_unordered(spread, CASES.items()))
    np.savez(sys.argv[1], P=P, D=D, JZ0=JZ0, JR0=JR0, LZ0=LZ0, **r)
