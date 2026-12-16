"""Figures of the write-up, from the files in results/."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.5, "legend.frameon": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlelocation": "left", "mathtext.fontset": "cm",
    "axes.labelcolor": INK, "pdf.fonttype": 42})


def save(f, n):
    f.savefig(f"figs/{n}.pdf", bbox_inches="tight")
    f.savefig(f"figs/{n}.png", bbox_inches="tight", dpi=160)


def oned():
    d = np.load("results/oned_omegaJ_rotated.npz")
    zm = 8 * d["zmax"]
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    i = np.argmin(np.abs(zm - 1.0))
    ph = d["thtrue"][i]
    o = np.argsort(ph)
    k = d["kap"][i]
    ax[0].plot(ph[o], d["r_e"][i][o], color=ORANGE, label=r"$\partial S/\partial J|_\omega$ only")
    ax[0].plot(ph[o], d["r_c"][i][o], color=BLUE, label="with parameter term")
    pr = 0.5 * k * np.sin(2 * d["the"][i])
    ax[0].plot(ph[o], (pr - pr.mean())[o], ":", color=INK, lw=1, label=r"$(\kappa/2)\sin 2\theta_e$")
    ax[0].set(xlabel=r"true angle $\Omega t$ [rad]", ylabel="angle error [rad]", ylim=(-0.14, 0.24),
              title=r"(a) one orbit, $z_{\max}=%.1f$ kpc" % zm[i])
    ax[0].legend(loc="upper right")
    ax[1].loglog(zm, d["r_e"].std(1), color=ORANGE)
    ax[1].loglog(zm, d["r_c"].std(1), color=BLUE)
    ax[1].loglog(zm, np.abs(d["kap"]) / np.sqrt(8), ":", color=INK, lw=1)
    ax[1].text(0.05, 1.3e-1, "without", color=INK, fontsize=7)
    ax[1].text(0.015, 2e-6, "with parameter term", color=INK, fontsize=7)
    ax[1].text(0.5, 8e-3, r"dotted: $|\kappa|/\sqrt{8}$", color=MUTED, fontsize=7)
    ax[1].set(xlabel=r"$z_{\max}$ [kpc]", ylabel="rms angle error [rad]", ylim=(1e-8, 1), title="(b) all held-out tori")
    ax[2].loglog(zm, d["br"][:, 0], color=ORANGE)
    ax[2].loglog(zm, d["br"][:, 1], color=BLUE)
    ax[2].set(xlabel=r"$z_{\max}$ [kpc]", ylabel=r"max $|\{z,v_z\}-1|$", ylim=(1e-13, 3), title="(c) canonicity of the map")
    save(f, "oned")


def ecdf(ax, x, **k):
    x = np.sort(np.abs(x))
    ax.step(x, (np.arange(len(x)) + 1) / len(x), where="post", **k)


def training():
    import glob
    import json
    import torch
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for L, c in ((12, AQUA), (24, ORANGE), (48, BLUE)):
        g = json.load(open("results/main_L48W20.json" if L == 48 else f"results/depth_L{L}W20.json"))
        l = np.array(g["log"])
        ax[0].loglog(l[1:, 0], l[1:, 3], color=c, label=r"$%d\times20$" % L)
    h = torch.load("results/heldout.pt")
    toy = (h["K0"].std(1, unbiased=False) / h["Eref"]).numpy()
    ax[0].axhline(np.median(toy), color=MUTED, lw=1, ls="--")
    ax[0].text(ax[0].get_xlim()[0] * 1.15, np.median(toy) * 0.72, "toy", color=MUTED, fontsize=7)
    ax[0].set(xlabel="LM iteration", ylabel=r"held-out rms $\delta H/(E-E_c)$", title="(a) depth")
    ax[0].legend(title="layers x width", title_fontsize=7)
    r = torch.load("results/main_L48W20.pt", weights_only=False)["per_torus"].numpy()
    ecdf(ax[1], toy, color=MUTED, label="toy")
    ecdf(ax[1], r, color=BLUE, label=r"flow $48\times20$")
    ax[1].set(xscale="log", xlabel=r"rms $\delta H/(E-E_c)$", ylabel="fraction of tori", title="(b) 128 held-out tori")
    ax[1].legend(loc="upper left")
    d = np.load("results/eval_main.npz")
    q = d["full_Om"][:, 2] / d["full_Om"][:, 0]
    g = np.maximum(d["toy_dJ"][:, 0], d["toy_dJ"][:, 2]), np.maximum(d["full_dJ"][:, 0], d["full_dJ"][:, 2])
    for x in (1.0, 1.5):
        ax[2].axvline(x, color=MUTED, lw=0.8, ls=":")
    ax[2].semilogy(q, g[0], "o", ms=3.5, color=MUTED, mew=0, label="toy")
    ax[2].semilogy(q, g[1], "o", ms=3.5, color=BLUE, mew=0, label="flow")
    ax[2].set(xlabel=r"$\Omega_z/\Omega_R$", ylabel=r"scatter $\delta J/J$ along the orbit", title="(c) resonances")
    ax[2].legend(loc="upper right")
    save(f, "training")


def sixd():
    d = np.load("results/eval_main.npz")
    f, ax = plt.subplots(2, 3, figsize=(7.2, 4.1), constrained_layout=True)
    V = (("toy", MUTED, "toy alone"), ("nolift", AQUA, r"flow, no $\phi$ lift"),
         ("frozen", ORANGE, "flow, no parameter term"), ("full", BLUE, "flow, full map"))
    nm = (r"\theta_R", r"\theta_\phi", r"\theta_z")
    r = d["full_Om"][:, 2] / d["full_Om"][:, 0]
    ok = (np.abs(r - 1) > 0.06) & (np.abs(r - 1.5) > 0.04)
    i = np.flatnonzero(ok)[np.argsort(d["full_dth"][ok, 0, 2])[ok.sum() // 2]]
    t = d["t"][i] * d["full_Om"][i, 0] / (2 * np.pi)
    for j in range(3):
        for v, c, lab in V:
            if (v == "nolift" and j != 1):
                continue
            s = t < 4
            ax[0, j].plot(t[s], d[v + "_e"][i, j][s], color=c, lw=1.2, label=lab)
            ecdf(ax[1, j], d[v + "_dth"][:, 0, j], color=c)
        ax[0, j].set(xlabel="radial periods", title="(%s) $%s$" % ("abc"[j], nm[j]))
        ax[1, j].set(xscale="log", xlabel=r"rms $\delta%s$ along orbit [rad]" % nm[j], title="(%s)" % "def"[j])
    ax[0, 0].set_ylabel("departure from $\\theta_0+\\Omega t$ [rad]")
    ax[1, 0].set_ylabel("fraction of orbits")
    h, l = ax[0, 1].get_legend_handles_labels()
    f.legend(h, l, loc="outside upper center", ncol=4)
    print("example orbit J", d["J"][:, i], "Oz/OR", r[i])
    save(f, "sixd")


def orbit():
    """a torus of the model against an orbit integrated in the potential"""
    from evaluate import Map
    d = np.load("results/eval_main.npz")
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    M, M0 = Map("results/main_L48W20.pt"), Map()
    i = np.argmin(np.abs(d["J"][0] - 0.05) + np.abs(d["J"][1] - 1.0) + np.abs(d["J"][2] - 0.04))
    J = d["J"][:, i]
    R, vR, z, vz, ph = d["orb"][i]
    ax[0].plot(8 * R, 8 * z, ".", ms=1.5, color=MUTED, label="integrated orbit")
    g = np.linspace(0, 2 * np.pi, 400)
    for k, tz in enumerate((0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)):
        x = M.forward(np.repeat(J[:, None], 400, 1), np.array([g, 0 * g, 0 * g + tz]))
        ax[0].plot(8 * x[0], 8 * x[2], color=BLUE, lw=1, label=r"model, $\theta_z=$ const" if k == 0 else None)
    ax[0].set(xlabel="$R$ [kpc]", ylabel="$z$ [kpc]", title="(a) torus")
    ax[0].legend(loc="upper right", fontsize=6)
    Lz = np.full(len(R), J[1])
    for m, c, lab in ((M0, MUTED, "toy"), (M, BLUE, "flow")):
        JJ, _ = m.inverse(R, vR, z, vz, ph, Lz)
        t = d["t"][i] * d["full_Om"][i, 0] / (2 * np.pi)
        s = t < 6
        for a, q in ((1, 0), (2, 2)):
            ax[a].plot(t[s], JJ[q][s] / J[q] - 1, color=c, lw=1, label=lab)
    for a, q in ((1, "R"), (2, "z")):
        ax[a].set(xlabel="radial periods", ylabel=r"$J_%s/J_{%s,0}-1$" % (q, q), title="(%s) action along the orbit" % "abc"[a])
        ax[a].legend(loc="upper right", ncol=2)
    print("orbit", J)
    save(f, "orbit")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n]()
