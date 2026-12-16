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


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n]()
