"""Is the toy family canonical in 6D?  M^T Omega M by 8th-order differences, for
the family (parameters follow the torus, derivative terms included)."""
import numpy as np
from make_data import family, tori

co = [(1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280)]
Om = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])


def cart(fam, y):
    """(theta_R, theta_phi, theta_z, J_R, L_z, J_z) -> (R, phi, z, pR, Lz, pz)"""
    R, vR, vT, z, vz, phi = fam(y[3], y[4], y[5], y[0], y[1], y[2])
    return np.array([R, phi, z, vR, R * vT, vz])


def symplectic_error(f, y, h, wrap=1):
    """max |M^T Om M - Om| per point, with the actions in units of themselves"""
    sc = np.stack([np.ones(y.shape[1])] * 3 + list(np.abs(y[3:])))
    M = []
    for i in range(6):
        c = 0
        for m, k in co:
            d = np.zeros_like(y)
            d[i] = m * h * sc[i]
            a = f(y + d) - f(y - d)
            a[wrap] = (a[wrap] + np.pi) % (2 * np.pi) - np.pi
            c = c + k * a / (h * sc[i])
        M.append(c)
    M = np.moveaxis(np.array(M), [0, 1, 2], [2, 1, 0])
    e = np.abs(np.einsum("nji,jk,nkl->nil", M, Om, M) - Om)
    sc = sc.T
    return (e * np.sqrt(sc[:, :, None] * sc[:, None, :])).max((1, 2)), M


if __name__ == "__main__":
    fam = family()
    rng = np.random.default_rng(0)
    jr, lz, jz = tori(200, 0, seed=5)
    y = np.array([*rng.uniform(0, 2 * np.pi, (3, 200)), jr, lz, jz])
    for h in (4e-3, 2e-3, 1e-3):
        m, M = symplectic_error(lambda y: cart(fam, y), y, h)
        print("h=%g  |M^T Om M - Om| median %.1e  90%% %.1e  max %.1e" % (h, np.median(m), np.quantile(m, .9), m.max()))
