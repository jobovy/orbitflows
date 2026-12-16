"""The toy map and its inverse, with and without the parameter term.

family angles  : theta = dS/dJ|_lam + dS/dlam dlam/dJ  (canonical; what we use)
frozen angles  : theta = dS/dJ|_lam of each torus's own Staeckel model, with its
                 lam = (delta, u0) held fixed (what one gets by treating the
                 parameters as constants)"""
import numpy as np
from galpy.potential import MWPotential2014, OblateStaeckelWrapperPotential
from galpy.actionAngle import actionAngleStaeckel


class Toy:
    def __init__(self, fam):
        self.fam = fam
        self.fwd = actionAngleStaeckel.from_inverse(fam, polish=True)

    def xv(self, J, th):
        """J, th: (3, N) in the order (R, phi, z) -> R, pR, z, pz, phi"""
        R, vR, vT, z, vz, phi = self.fam(J[0], J[1], J[2], th[0], th[1], th[2])
        return R, vR, z, vz, phi

    def freqs(self, J):
        return np.array(self.fam.Freqs(J[0], J[1], J[2]))

    def aa(self, R, pR, z, pz, phi, Lz):
        o = self.fwd.actionsFreqsAngles(R, pR, Lz / R, z, pz, phi)
        return np.array(o[:3]), np.array(o[6:9])

    def params(self, J):
        """(delta, u0) of the torus J = (J_R, L_z, J_z): delta from the family,
        u0 from its rule (harmonic mean of the turning spheroids' radii in the
        plane; theta_R = 0, pi are the u turning points)"""
        from make_data import points
        th = np.array([[0.0, np.pi], [0.3, 0.3]])
        R, _, z, _, _ = points(self.fam, *(np.atleast_1d(j) for j in J), th)
        d = self.delta(J)
        a, b = np.sqrt(R**2 + (z + d) ** 2), np.sqrt(R**2 + (z - d) ** 2)
        Rt = d * np.sinh(np.arccosh(np.maximum((a + b) / (2 * d), 1)))
        return d, np.arcsinh(2 * Rt[0] * Rt[1] / (Rt[0] + Rt[1]) / d)

    def delta(self, J, grad=False):
        """the torus's focal length (and dln delta/d(J_R, L_z, J_z))"""
        T = self.fam._interp_tables(float(J[0]), float(J[2]), float(J[1]))
        if not grad:
            return float(T["delta"])
        return float(T["delta"]), T["ddelta"][[0, 2, 1]] / T["delta"]

    def frozen(self, J, R, pR, z, pz, phi, Lz):
        """actions and angles in the one Staeckel model of the torus J"""
        d, u0 = self.params(J)
        aA = actionAngleStaeckel(pot=OblateStaeckelWrapperPotential(pot=MWPotential2014, delta=d, u0=u0),
                                 delta=d, c=True, order=100)
        o = aA.actionsFreqsAngles(R, pR, Lz / R, z, pz, phi)
        return np.array(o[:3]), np.array(o[6:9])
