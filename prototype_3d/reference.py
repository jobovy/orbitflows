"""Independent reference: galpy's adiabatic transformation (Paper III) from the
same toy family.  Its actions at points of orbits, and their scatter along an
orbit, which bounds its own error."""
import sys
import time
import warnings
import numpy as np
from galpy.potential import MWPotential2014
from galpy.actionAngle import actionAngleAdiabaticApprox, actionAngleStaeckel
from make_data import family

warnings.filterwarnings("ignore")


def reference(R, pR, z, pz, phi, Lz, tintJ, fam):
    a = actionAngleAdiabaticApprox(pot=MWPotential2014, aA=actionAngleStaeckel.from_inverse(fam), tintJ=tintJ)
    o = a(R, pR, Lz / R, z, pz, phi)
    return np.array([np.ravel(x) for x in o[:3]])


if __name__ == "__main__":
    d = np.load(sys.argv[1])  # an evaluate.py output: orbits (n, 5, nt)
    J, orb = d["J"], d["orb"]
    k = np.linspace(0, orb.shape[2] - 1, 12).astype(int)
    x = orb[:, :, k].transpose(1, 0, 2).reshape(5, -1)
    Lz = np.repeat(J[1], len(k))
    fam = family()
    for T in [float(a) for a in sys.argv[3:]]:
        t = time.time()
        Jr = reference(*x, Lz, T, fam).reshape(3, -1, len(k))
        s = Jr.std(2) / J
        e = Jr.mean(2) / J - 1
        print("tintJ %g (%.0f s): reference scatter JR, Jz median %.1e %.1e | mean(ref)/J-1 median |.| %.1e %.1e"
              % (T, time.time() - t, np.nanmedian(s[0]), np.nanmedian(s[2]), np.nanmedian(abs(e[0])), np.nanmedian(abs(e[2]))), flush=True)
    np.savez(sys.argv[2], Jref=Jr, J=J)
