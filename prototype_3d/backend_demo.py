"""T = F o tau end to end in torch with galpy v2 (run with v2 on the path): the
toy family is evaluated with torch tensors, so the Jacobian of the whole 6D map
and the frequencies d<H>/dJ come from automatic differentiation."""
import os
import pickle
import sys
import time
import torch
import galpy
from galpy.actionAngle import actionAngleStaeckelInverse
from galpy.potential import MWPotential2014, evaluatePotentials
from potential import Axi3D
from symflow import Flow

torch.set_default_dtype(torch.float64)
print("galpy", galpy.__version__)
fn = "results/family_v2.pkl"
if os.path.exists(fn):
    fam = pickle.load(open(fn, "rb"))
else:
    fam = actionAngleStaeckelInverse(pot=MWPotential2014, delta="fit", u0="torus", setup_interp=True, Rmin=0.3,
                                     Rmax=2.2, Rinf=5.0, nE=13, nLz=11, nI3=11, mm_npt=64, progressbar=False)
    pickle.dump(fam, open(fn, "wb"))
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
flow, ax = Flow.load(torch.load(sys.argv[1], weights_only=False)["flow"], dev), Axi3D()


def T(y):
    """(theta_R, theta_phi, theta_z, J_R, L_z, J_z) -> (R, phi, z, pR, Lz, pz)"""
    R, vR, vT, z, vz, phi = fam(y[:, 3], y[:, 4], y[:, 5], y[:, 0], y[:, 1], y[:, 2])
    L = y[:, 4]
    X, p, q = flow.apply(*ax.to_flow(R, vR, z, vz, phi, L)[:2], L, ax.to_flow(R, vR, z, vz, phi, L)[2])
    R, pR, z, pz, q = ax.from_flow(X, p, q, L)
    return torch.stack([R, q, z, pR, L, pz], -1)


def H(x):
    return 0.5 * (x[:, 3] ** 2 + (x[:, 4] / x[:, 0]) ** 2 + x[:, 5] ** 2) + evaluatePotentials(
        MWPotential2014, x[:, 0], x[:, 2], use_physical=False)


g = torch.Generator().manual_seed(1)
n = 256
u = torch.rand(n, 6, generator=g).to(dev)
y = torch.cat([2 * torch.pi * u[:, :3], torch.stack([0.002 + 0.14 * u[:, 3] ** 2, 0.55 + u[:, 4], 0.002 + 0.09 * u[:, 5] ** 2], -1)], -1)
y.requires_grad_(True)
t = time.time()
x = T(y)
M = torch.stack([torch.autograd.grad(x[:, i].sum(), y, retain_graph=True)[0] for i in range(6)], 1)
Om = torch.zeros(6, 6, device=dev)
Om[:3, 3:], Om[3:, :3] = torch.eye(3), -torch.eye(3)
s = torch.cat([torch.ones(n, 3, device=dev), y[:, 3:].detach()], 1).sqrt()
e = ((M.transpose(1, 2) @ Om @ M - Om) * s[:, :, None] * s[:, None, :]).abs().amax((1, 2))
print("autodiff Jacobian of the 6D map, %s, %.1f s: |M^T Om M - Om| median %.1e max %.1e" % (dev, time.time() - t, e.median(), e.max()))
# frequencies of one torus by autodiff through the torus mean
J = torch.tensor([0.03, 1.0, 0.02], device=dev, requires_grad=True)
k = 32
a = 2 * torch.pi * torch.arange(k, device=dev) / k
th = torch.stack([a.repeat_interleave(k), 0 * a.repeat_interleave(k), a.repeat(k)], -1)
K = H(T(torch.cat([th, J.expand(k * k, 3)], -1)))
print("Omega = d<H>/dJ by autodiff:", torch.autograd.grad(K.mean(), J)[0].cpu().numpy(), " rms dH %.1e" % K.std())
print("toy family's frequencies     :", [float(o) for o in fam.Freqs(0.03, 1.0, 0.02)])
