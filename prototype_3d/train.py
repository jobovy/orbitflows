"""Train the meridional flow on the energy variance over the toy tori (LM)."""
import argparse
import json
import time
import torch
from symflow import LM, Flow, action_weight
from potential import Axi3D

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--data", default="results/train512x512.pt")
ap.add_argument("--held", default="results/heldout.pt")
ap.add_argument("--L", type=int, default=12)
ap.add_argument("--W", type=int, default=48)
ap.add_argument("--frames", default="rotated")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--time", type=float, default=600)
ap.add_argument("--iters", type=int, default=10**9)
ap.add_argument("--device", default="cpu")
ap.add_argument("--jac32", action="store_true", help="accumulate the normal matrix in float32")
ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--eps", type=float, default=0.0, help="> 0: action-weighted loss with this floor of |k.Om|/Om_R")
ap.add_argument("--resume", default="")
ap.add_argument("--grow", type=int, default=0, help="append this many new layers after --resume")
ap.add_argument("--fresh", action="store_true", help="start the iteration count and log anew after --resume")
ap.add_argument("--every", type=int, default=10)
A = ap.parse_args()
dev = A.device
tg = Axi3D()
d, h = torch.load(A.data), torch.load(A.held)
for e in (d, h):
    if len(e["Lz"]) == len(e["Eref"]):  # stored per torus
        e["Lz"] = e["Lz"].repeat_interleave(e["Nth"], 0)
npar = d["Lz"].shape[1] - 1 if d["Lz"].ndim == 2 else 0  # parameters of the potential
mv = lambda e: {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in e.items()}
d, h = mv(d), mv(h)
l = torch.log(d["Lz"][:, 0] if npar else d["Lz"])
m, hw = float(0.5 * (l.max() + l.min())), float(0.5 * (l.max() - l.min()))
it0, t_prev, log = 0, 0.0, []
if A.resume:
    ck = torch.load(A.resume, weights_only=False)
    flow = Flow.load(ck["flow"], dev)
    if A.fresh:
        ck["lam"] = 1e-3
    else:
        it0, t_prev, log = ck["it"], ck["t"], ck["log"]
    if A.grow:
        flow.grow(A.grow, seed=100 + flow.L)
else:
    flow = Flow(A.L, A.W, 2, [1.4, 2.5], [(1.0, 8.0), (2.0, 40.0)], lz=(m, hw),
                seed=A.seed, a0=1e-6, device=dev, frames=A.frames)
if npar and not flow.hp:
    flow.widen((0.35, 0.35, 0.5))  # make_data_params.HP
wt = action_weight(d["Om"][:, 0], d["Om"][:, 1], d["Nth"], d["gen"], A.eps) if A.eps > 0 else None
lm = LM(flow, d["X"], d["p"], d["Lz"], d["Eref"], d["Nth"], tg, chunk=A.chunk,
        jac_dtype=torch.float32 if A.jac32 else torch.float64, weight=wt)
if A.resume:
    lm.lam = ck["lam"]


def held(e=h, full=False):
    K = []
    for i in range(0, len(e["X"]), 32768):
        s = slice(i, i + 32768)
        K.append(tg.K(*flow.apply(e["X"][s], e["p"][s], e["Lz"][s])[:2], e["Lz"][s]))
    K = torch.cat(K).reshape(len(e["Eref"]), -1)
    r = K.std(1, unbiased=False) / e["Eref"]
    return r if full else (float(r.median()), float(r.mean()), float(r.max()))


def save():
    torch.save(dict(flow=flow.state(), it=it, t=t_prev + time.time() - t0, log=log, lam=lm.lam,
                    args=vars(A), per_torus=held(full=True).cpu()), A.out + ".pt")
    json.dump(dict(args=vars(A), P=flow.P, log=log), open(A.out + ".json", "w"))


t0, it = time.time(), it0
with torch.no_grad():
    if not log:
        log.append((0, 0.0, float(torch.linalg.norm(lm.residual())), *held()))
    print("P", flow.P, "N", len(d["X"]), "start", log[-1], flush=True)
    while time.time() - t0 < A.time and it - it0 < A.iters:
        it += 1
        L1, ok = lm.step()
        if it % A.every == 0 or not ok:
            log.append((it, t_prev + time.time() - t0, L1**0.5, *held()))
            print("%d %.0fs train %.3e held med %.3e mean %.3e max %.3e lam %.1e" % (*log[-1], lm.lam), flush=True)
            save()
        if not ok and lm.lam > 1e6:
            print("no descent")
            break
    save()
