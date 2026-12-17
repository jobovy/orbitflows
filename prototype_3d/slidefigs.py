"""Figures of the slides (larger type, fewer panels than figures.py)."""
import json
import matplotlib.pyplot as plt
import numpy as np
import torch
from figures import AQUA, BLUE, INK, MUTED, ORANGE, VIOLET, ecdf

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.6})
SIZE = (5.9, 2.45)


def save(f, n):
    f.savefig(f"slides/{n}.pdf")
    if n in ("refine", "dials", "discs", "delta", "refmap", "torusdelta", "resflag", "lamdelta"):
        f.savefig(f"figs/{n}.pdf")  # also in the write-up
    plt.close(f)


def fig(n=2, size=SIZE):
    return plt.subplots(1, n, figsize=size, constrained_layout=True)


A = np.load("results/eval_action_L48W20.npz")
ratio = A["full_Om"][:, 2] / A["full_Om"][:, 0]


def oned():
    d = np.load("results/oned_omegaJ_rotated.npz")
    zm = 8 * d["zmax"]
    i = np.argmin(np.abs(zm - 1.0))
    ph = d["thtrue"][i]
    o = np.argsort(ph)
    f, ax = fig()
    ax[0].plot(ph[o], d["r_e"][i][o], color=ORANGE, label="without the term")
    ax[0].plot(ph[o], d["r_c"][i][o], color=BLUE, label="with the term")
    ax[0].set(xlabel=r"true angle $\Omega t$ [rad]", ylabel="angle error [rad]", ylim=(-0.13, 0.21),
              title=r"one orbit, $z_{\max}=%.1f$ kpc" % zm[i])
    ax[0].legend(loc="upper right")
    ax[1].loglog(zm, d["r_e"].std(1), color=ORANGE)
    ax[1].loglog(zm, d["r_c"].std(1), color=BLUE)
    ax[1].text(0.05, 1.3e-1, "without", color=INK, fontsize=8)
    ax[1].text(0.015, 2e-6, "with the term", color=INK, fontsize=8)
    ax[1].set(xlabel=r"$z_{\max}$ [kpc]", ylabel="rms angle error [rad]", ylim=(1e-8, 1), title="all held-out orbits")
    save(f, "oned")


def training():
    h = torch.load("results/heldout.pt")
    toy = (h["K0"].std(1, unbiased=False) / h["Eref"]).numpy()
    f, ax = fig()
    for L, c in ((12, AQUA), (24, ORANGE), (48, BLUE)):
        g = json.load(open("results/energy_L48W20.json" if L == 48 else f"results/depth_L{L}W20.json"))
        l = np.array(g["log"])
        ax[0].loglog(l[1:, 0], l[1:, 3], color=c, label="%d layers" % L)
    ax[0].axhline(np.median(toy), color=MUTED, lw=1, ls="--")
    ax[0].text(5, np.median(toy) * 0.7, "toy", color=MUTED, fontsize=8)
    ax[0].set(xlabel="LM iteration", ylabel=r"median rms $\delta H/(E-E_c)$", title="depth helps", ylim=(6e-5, 4.5e-3))
    ax[0].legend(loc="upper right", ncol=2, columnspacing=1)
    ecdf(ax[1], toy, color=MUTED, label="toy")
    for n, c, lab in (("energy", BLUE, "energy loss"), ("action", VIOLET, "action-weighted")):
        ecdf(ax[1], torch.load(f"results/{n}_L48W20.pt", weights_only=False)["per_torus"].numpy(), color=c, label=lab)
    ax[1].set(xscale="log", xlabel=r"rms $\delta H/(E-E_c)$", ylabel="fraction of tori", title="128 held-out tori, 48 layers",
              ylim=(-0.03, 1.55), yticks=[0, 0.25, 0.5, 0.75, 1])
    ax[1].legend(loc="upper left")
    save(f, "training")


def angles():
    ok = (np.abs(ratio - 1) > 0.12) & (np.abs(ratio - 1.5) > 0.06)
    i = np.flatnonzero(ok)[np.argsort(A["full_dth"][ok, 0, 2])[ok.sum() // 2]]
    t = A["t"][i] * A["full_Om"][i, 0] / (2 * np.pi)
    s = t < 4
    f, ax = fig(size=(5.9, 2.5))
    for a, j, v, c, lab, nm in ((0, 2, "frozen", ORANGE, "without the parameter term", r"\theta_z"),
                                (1, 1, "nolift", AQUA, r"without the $\phi$ lift", r"\theta_\phi")):
        ax[a].plot(t[s], 1e3 * A[v + "_e"][i, j][s], color=c, label=lab)
        ax[a].plot(t[s], 1e3 * A["toy_e"][i, j][s], color=MUTED, label="toy alone")
        ax[a].plot(t[s], 1e3 * A["full_e"][i, j][s], color=BLUE, label="full map")
        lo, hi = ax[a].get_ylim()
        ax[a].set_ylim(lo, hi + 0.62 * (hi - lo))
        ax[a].set(xlabel="radial periods", ylabel=r"error in $%s$ [$10^{-3}$ rad]" % nm)
        ax[a].set_yticks([y for y in ax[a].get_yticks() if lo <= y <= hi])
        ax[a].set_ylim(lo, hi + 0.62 * (hi - lo))
        ax[a].legend(loc="upper right")
    save(f, "angles")


def orbit():
    from evaluate import Map
    M, M0 = Map("results/action_L48W20.pt"), Map()
    J0 = A["J"]
    i = np.argmin(np.abs(J0[0] - 0.06) / 0.05 + np.abs(J0[1] - 1.0) / 0.4 + np.abs(J0[2] - 0.06) / 0.04 + 99 * (np.abs(ratio - 1) < 0.08))
    J = J0[:, i]
    R, vR, z, vz, ph = A["orb"][i]
    f, ax = fig()
    ax[0].plot(8 * R, 8 * z, ".", ms=1.8, color=MUTED, label="integrated orbit")
    g = np.linspace(0, 2 * np.pi, 400)
    for k in range(4):
        x = M.forward(np.repeat(J[:, None], 400, 1), np.array([g, 0 * g, 0 * g + k * np.pi / 2]))
        ax[0].plot(8 * x[0], 8 * x[2], color=BLUE, lw=1.2, label=r"model, $\theta_z$ const" if k == 0 else None)
    lo, hi = ax[0].get_ylim()
    ax[0].set(xlabel="$R$ [kpc]", ylabel="$z$ [kpc]", ylim=(lo, hi + 0.45 * (hi - lo)))
    ax[0].set_yticks([y for y in ax[0].get_yticks() if lo <= y <= hi])
    ax[0].set_ylim(lo, hi + 0.45 * (hi - lo))
    ax[0].legend(loc="upper right")
    t = A["t"][i] * A["full_Om"][i, 0] / (2 * np.pi)
    s = t < 6
    for m, c, lab in ((M0, MUTED, "toy"), (M, BLUE, "flow")):
        JJ, _ = m.inverse(R, vR, z, vz, ph, np.full(len(R), J[1]))
        ax[1].plot(t[s], JJ[2][s] / J[2] - 1, color=c, lw=1.2, label=lab)
    lo, hi = ax[1].get_ylim()
    ax[1].set(xlabel="radial periods", ylabel=r"$J_z/J_{z,0}-1$", ylim=(lo, hi + 0.25 * (hi - lo)))
    ax[1].legend(loc="upper right", ncol=2)
    print("orbit", J, "Oz/OR", ratio[i], "scatter toy, flow", A["toy_dJ"][i], A["full_dJ"][i])
    save(f, "orbit")


def refine():
    """what the refinement does to the actions: one orbit, and all 64"""
    from evaluate import Map
    from refine import Refine
    M = Map("results/action_L48W20.pt")
    J0 = A["J"]
    i = np.argmin(np.abs(J0[0] - 0.06) / 0.05 + np.abs(J0[1] - 1.0) / 0.4 + np.abs(J0[2] - 0.06) / 0.04 + 99 * (np.abs(ratio - 1) < 0.08))
    R, vR, z, vz, ph = A["orb"][i]
    JJ, th = M.inverse(R, vR, z, vz, ph, np.full(len(R), J0[1, i]))
    J2, _ = Refine(M, A["full_Jm"][i : i + 1].T, 256)(0, JJ, th)
    t = A["t"][i] * A["full_Om"][i, 0] / (2 * np.pi)
    s = t < 6
    f, ax = fig()
    ax[0].plot(t[s], 1e4 * (JJ[2][s] / JJ[2].mean() - 1), color=BLUE, lw=1.2, label="flow")
    ax[0].plot(t[s], 1e4 * (J2[2][s] / J2[2].mean() - 1), color=ORANGE, lw=1.6, label="flow + refinement")
    lo, hi = ax[0].get_ylim()
    ax[0].set(xlabel="radial periods", ylabel=r"$J_z/\langle J_z\rangle-1$ [$10^{-4}$]", ylim=(lo, hi + 0.3 * (hi - lo)), title="one orbit")
    ax[0].legend(loc="upper right", ncol=2, columnspacing=1)
    F, T = np.load("results/refine_action_L48W20_n256.npz"), np.load("results/refine_toy_n256.npz")
    for d, k, c, ls, lab in ((T, "before", MUTED, "-", "toy"), (T, "refined", MUTED, "--", "toy + refinement"),
                             (F, "before", BLUE, "-", "flow"), (F, "refined", ORANGE, "-", "flow + refinement")):
        ecdf(ax[1], d[k][:, :2].max(1), color=c, ls=ls, label=lab)
    ax[1].set(xscale="log", xlabel=r"scatter $\delta J/J$ along the orbit", ylabel="fraction of orbits", title="64 orbits",
              ylim=(-0.03, 1.75), yticks=[0, 0.25, 0.5, 0.75, 1])
    ax[1].legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.5)
    save(f, "refine")


def resonances():
    q = np.load("results/reference.npz")
    F = np.load("results/refine_action_L48W20_n256.npz")["refined"][:, :2].max(1)
    ref = np.max((q["Jref"].std(2) / q["J"])[[0, 2]], axis=0)
    f, ax = fig(1, (5.9, 2.6))
    for x, n in ((1.0, "1:1"), (1.5, "3:2")):
        ax.axvline(x, color=MUTED, lw=0.8, ls=":")
        ax.text(x + 0.008, 4e-9, n, color=MUTED, fontsize=8)
    for y, c, m, lab in ((np.max(A["toy_dJ"][:, [0, 2]], 1), MUTED, "o", "toy"), (np.max(A["full_dJ"][:, [0, 2]], 1), BLUE, "o", "flow"), (F, ORANGE, "o", "flow + refinement"),
                         (ref, INK, "^", "reference")):
        ax.semilogy(ratio, y, m, ms=4.5, color=c, mec="white", mew=0.5, label=lab)
    ax.set(xlabel=r"$\Omega_z/\Omega_R$", ylabel=r"scatter $\delta J/J$ along the orbit", ylim=(1.5e-9, 2))
    ax.legend(loc="upper right", ncol=4, columnspacing=1, handletextpad=0.2)
    save(f, "resonances")


def dials():
    """1D: the vertical frequency as each parameter of the disc is changed"""
    d, HP = np.load("results/oned_par_fixed.npz"), (0.35, 0.35, 0.5)
    f, ax = plt.subplots(1, 3, figsize=SIZE, constrained_layout=True, sharey=True)
    for i, nm in enumerate(("mass", "scale length", "scale height")):
        for k, c in ((1, ORANGE), (0, INK), (-1, BLUE)):
            J, Om, ex = d[f"dial{i}{k}"]
            ax[i].semilogx(J, ex, color=c, lw=1.2)
            ax[i].semilogx(J[1::4], Om[1::4], "o", ms=4, color=c, mec="white", mew=0.5, label=r"$\times%.2f$" % np.exp(k * HP[i]))
        ax[i].set(title="disc " + nm, xlabel=r"$J_z$ [$R_0v_0$]", ylim=(0.8, 3.6))
        ax[i].legend(loc="lower left", handletextpad=0.1)
    ax[0].set_ylabel(r"$\Omega_z$ [$v_0/R_0$]")
    save(f, "dials")


def discs():
    """3D: orbits in discs that the flow was not trained on, for the two toys"""
    f, ax = plt.subplots(1, 2, figsize=(6.9, 2.2), constrained_layout=True, sharex=True, sharey=True)
    for a, k, nm in zip(ax, ("fixed", "rebuilt"), ("same toy for every disc", "toy rebuilt for each disc")):
        d = np.load(f"results/evp_{k}.npz")
        for v, c, lab in (("toy", MUTED, "toy"), ("flow", BLUE, "flow"), ("refined", ORANGE, "flow + refinement")):
            ecdf(a, d[v + "_dJ"][:, [0, 2]].max(1), color=c, label=lab)
        a.set(xscale="log", xlabel=r"scatter $\delta J/J$ along the orbit", title=nm, ylim=(-0.03, 1.03))
    ax[0].set_ylabel("fraction of orbits")
    f.legend(*ax[1].get_legend_handles_labels(), loc="outside right center", handlelength=1.5)
    save(f, "discs")


def delta():
    """the toy's focal length as each parameter of the disc is changed"""
    d, HP = np.load("results/toytable_test.npz"), (0.35, 0.35, 0.5)
    f, ax = plt.subplots(1, 3, figsize=(5.9, 2.15), constrained_layout=True, sharey=True)
    for i, nm in enumerate(("mass", "scale length", "scale height")):
        for k, c in ((1, ORANGE), (0, INK), (-1, BLUE)):
            ax[i].semilogx(d["jz"], 8 * d[f"fit{i}{k}"], color=c, lw=1.2)
            ax[i].semilogx(d["jz"][1::5], 8 * d[f"built{i}{k}"][1::5], "o", ms=4, color=c, mec="white", mew=0.5, label=r"$\times%.2f$" % np.exp(k * HP[i]))
        ax[i].set(title="disc " + nm, xlabel=r"$J_z$ [$R_0v_0$]", ylim=(2.1, 8.6), yticks=[3, 4, 5, 6])
        ax[i].legend(loc="upper right", handletextpad=0.1, labelspacing=0.2)
    ax[0].set_ylabel(r"$\Delta$ [kpc]")
    save(f, "delta")


def refmap():
    """the refinement as one stored map: energy on held-out tori, actions along orbits"""
    d, F = np.load("results/refmap_action_L48W20.npz"), np.load("results/refine_action_L48W20_n256.npz")
    f, ax = fig(size=(5.9, 2.3))
    ecdf(ax[0], d["dH flow"], color=BLUE, label="flow")
    ecdf(ax[0], d["dH refined"], color=ORANGE, label="flow + refinement map")
    ax[0].set(xscale="log", xlabel=r"rms $\delta H/(E-E_c)$", ylabel="fraction of tori", title="128 held-out tori")
    ecdf(ax[1], F["before"][:, :2].max(1), color=BLUE, label="flow")
    ecdf(ax[1], F["refined"][:, :2].max(1), color=MUTED, ls="--", label="refined orbit by orbit")
    ecdf(ax[1], d["orbits"][:, :2].max(1), color=ORANGE, label="refinement map")
    ax[1].set(xscale="log", xlabel=r"scatter $\delta J/J$ along the orbit", ylabel="fraction of orbits", title="64 orbits")
    for a in ax:
        a.set(ylim=(-0.03, 1.6), yticks=[0, 0.25, 0.5, 0.75, 1])
        a.legend(loc="upper left")
    save(f, "refmap")


def torusdelta():
    """Delta and the reference curve from torus to torus, and what following them gains"""
    d = np.load("results/deltarule.npz")
    f, ax = plt.subplots(1, 3, figsize=(6.3, 2.3), constrained_layout=True)
    for i, c in ((2, ORANGE), (1, INK), (0, BLUE)):
        D, u0 = d["P"][i, 1].T
        ax[0].semilogx(d["JZ0"], 8 * D, color=c)
        ax[1].semilogx(d["JZ0"], 8 * D * np.sinh(u0), color=c)
        ax[1].text(1.1e-3, 8 * (D * np.sinh(u0))[0] + 0.5, "$L_z=%.1f$" % d["LZ0"][i], color=INK, fontsize=8)
    ax[0].text(1.5e-3, 6.5, "$L_z=1.5$", color=INK, fontsize=8)
    ax[0].text(1.1e-3, 3.65, "$L_z=0.6$", color=INK, fontsize=8)
    ax[0].set(xlabel=r"$J_z$ [$R_0v_0$]", title=r"focal length $\Delta$ [kpc]", ylim=(2.5, 7.1))
    ax[1].set(xlabel=r"$J_z$ [$R_0v_0$]", title=r"$\Delta\,\sinh u_0$ [kpc]", ylim=(0, 16.5))
    for k, c, lab in (("0.4, one", MUTED, r"one $\Delta$, one $u_0$"), ("0.4, torus", ORANGE, r"one $\Delta$, own $u_0$"), ("fit, torus", BLUE, r"own $\Delta$, own $u_0$")):
        ecdf(ax[2], d[k], color=c, label=lab)
    ax[2].set(xscale="log", xlabel=r"toy alone: rms $\delta H/(E-E_c)$", title="fraction of 128 tori", ylim=(-0.03, 1.75), yticks=[0, 0.5, 1])
    ax[2].legend(loc="upper left", handlelength=1.3)
    save(f, "torusdelta")


def resflag():
    """where the islands are, and the flag against long orbits"""
    from refmap import Gen
    from resflag import RES, Flag, swing
    d, gen = np.load("results/resflag.npz"), Gen("results/reftable.npz")
    f, ax = fig(size=(5.9, 2.4))
    for (nm, k), c, z0, y in zip(list(RES.items())[:2], (BLUE, ORANGE), (0.047, 0.006), (0.056, 0.0105)):
        F, jr = Flag(gen, k), np.linspace(0.004, 0.155, 150)
        J = np.array([jr, 0 * jr + 1.0, 0 * jr + z0])
        C = J + F.k[:, None] * F.centre(J)
        C = C[:, np.isfinite(C[0])]
        w = F(C)[1]
        a, b = C - F.k[:, None] * w, C + F.k[:, None] * w  # the island's edges, along k
        ax[0].fill(np.r_[a[0], b[0][::-1]], np.r_[a[2], b[2][::-1]], color=c, lw=0.8)
        ax[0].text(0.075, y, nm, color=INK, fontsize=8)
        print(nm, "half-width in J_z: median %.1e max %.1e" % (np.median(2 * w), 2 * w.max()))
    ax[0].set(xlabel=r"$J_R$ [$R_0v_0$]", ylabel=r"$J_z$ [$R_0v_0$]", title="islands at $L_z=1$", xlim=(0, 0.15), ylim=(0, 0.1))
    k = np.linspace(0, 1, 100), np.linspace(1, 4.2, 200)
    for q in k:
        ax[1].plot(q, swing(q - 1e-9 * (q is k[0])), color=MUTED, lw=1.2, label="pendulum" if q is k[0] else None)
    ax[1].axvline(1, color=MUTED, lw=0.8, ls=":")
    t = d["turns"] < 1
    ok = d["w"] > 1e-4
    for m, c, lab in ((t, ORANGE, "trapped"), (~t, BLUE, "not trapped")):
        ax[1].plot(d["kap"][m & ok], (d["meas"] / np.maximum(d["w"], 1e-30))[m & ok], "o", ms=4, color=c, mec="white", mew=0.5, label=lab)
    ax[1].set(xlabel=r"$\kappa$ from one point of the orbit", title="swing of $J$ / half-width of island", ylim=(0, 1.25), xlim=(-0.05, 4.2))
    ax[1].legend(loc="upper right")
    print("left out (narrow islands)", (~ok).sum())
    save(f, "resflag")


def lamdelta():
    """Delta(J, disc) and Delta sinh u0 (J, disc) against each parameter of the disc"""
    d = np.load("results/lamdelta.npz")
    f, ax = plt.subplots(2, 3, figsize=(6.3, 3.0), constrained_layout=True, sharex="col", sharey="row")
    for i, nm in enumerate(("mass", "scale length", "scale height")):
        for q in range(2):
            a = ax[q, i]
            for j, c in enumerate((BLUE, INK, ORANGE)):
                a.plot(np.exp(d["x"] * d["HP"][i]), 8 * d["fit"][i, :, q, j], color=c, lw=1.3, label="$J_z=%g$" % d["jz"][j])
                a.plot(np.exp(d["xb"] * d["HP"][i]), 8 * d["built"][i, :, q, j], "o", ms=4, color=c, mec="white", mew=0.5)
            a.set_xscale("log")
            t = [0.7, 1, 1.4] if i < 2 else [0.6, 1, 1.6]
            a.set_xticks(t, ["%g" % v for v in t])
            a.minorticks_off()
        ax[0, i].set_title("disc " + nm)
        ax[1, i].set_xlabel(nm + " / standard")
    ax[0, 0].set_ylabel(r"$\Delta$ [kpc]")
    ax[1, 0].set_ylabel(r"$\Delta\,\sinh u_0$ [kpc]")
    f.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside right center", handlelength=1.3)
    save(f, "lamdelta")


if __name__ == "__main__":
    import sys
    for g in sys.argv[1:] or ("oned", "training", "angles", "orbit", "refine", "resonances", "dials", "discs", "delta", "refmap", "torusdelta", "resflag", "lamdelta"):
        globals()[g]()
