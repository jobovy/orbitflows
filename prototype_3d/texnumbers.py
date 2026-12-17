"""The numbers of the write-up as LaTeX macros, from the files in results/."""
import json
import numpy as np
import torch

D = {}


def sci(x, n=1):
    m, e = ("%.*e" % (n, x)).split("e")
    return r"\ensuremath{%s\times10^{%d}}" % (m, int(e))


o = json.load(open("results/oned_omegaJ_rotated.json"))
D.update(oneHeld=sci(o["held"]), oneIt=str(o["iters"]), oneThU=sci(o["th_rms_uncorr"]), oneThUmax="%.2f" % o["th_max_uncorr"],
         oneThC=sci(o["th_rms_corr"]), oneThCmax=sci(o["th_max_corr"]), oneBrU="%.2f" % o["bracket_uncorr"],
         oneBrC=sci(o["bracket_corr"]), oneJ=sci(o["J_median"]), onePar=str(o["P"]))
h = torch.load("results/heldout.pt")
toy = (h["K0"].std(1, unbiased=False) / h["Eref"]).numpy()
D.update(toyMed=sci(np.median(toy)), toyMax=sci(toy.max()))
ref = np.load("results/reference.npz")
for tag, nm in (("Act", "action_L48W20"), ("Ene", "energy_L48W20"), ("Big", "action_L72W20")):
    try:
        g = json.load(open(f"results/{nm}.json"))
        S, d = json.load(open(f"results/eval_{nm}.json")), np.load(f"results/eval_{nm}.npz")
    except FileNotFoundError:
        print("no", nm)
        continue
    l = g["log"][-1]
    D.update({tag + "P": str(g["P"]), tag + "It": str(l[0]), tag + "H": "%.1f" % (l[1] / 3600), tag + "dH": sci(l[3]), tag + "dHmax": sci(l[5])})
    r = d["full_Om"][:, 2] / d["full_Om"][:, 0]
    near = (np.abs(r - 1) < 0.06) | (np.abs(r - 1.5) < 0.04)
    D[tag + "Nnear"] = str(int(near.sum()))
    for v, t in (("toy", "T"), ("full", "F"), ("nolift", "N"), ("frozen", "Z")):
        for q, i in (("R", 0), ("z", 2)):
            x = d[v + "_dJ"][:, i]
            D[f"{tag}{t}J{q}"], D[f"{tag}{t}J{q}far"], D[f"{tag}{t}J{q}near"] = (sci(np.median(a)) for a in (x, x[~near], x[near]))
        for i, q in enumerate(("R", "p", "z")):
            D[f"{tag}{t}th{q}"] = sci(np.median(d[v + "_dth"][:, 0, i]))
            D[f"{tag}{t}th{q}far"] = sci(np.median(d[v + "_dth"][~near, 0, i]))
    for k, t in (("toy family", "T"), ("d<K>/dJ toy tori", "K"), ("d<K>/dJ flow", "F")):
        for i, q in enumerate(("R", "p", "z")):
            D[f"{tag}Om{t}{q}"] = sci(S["Omega"][k][i][0])
    D.update({tag + "Sy": sci(S["symplectic"]["full"][0]), tag + "SyN": sci(S["symplectic"]["nolift"][0]),
              tag + "SyMax": sci(S["symplectic"]["full"][2]), tag + "RtJ": sci(S["roundtrip"]["J"][2]), tag + "RtTh": sci(S["roundtrip"]["theta"][2])})
d = np.load("results/eval_action_L48W20.npz")
assert np.array_equal(d["J"], ref["J"])
r = d["full_Om"][:, 2] / d["full_Om"][:, 0]
near = (np.abs(r - 1) < 0.06) | (np.abs(r - 1.5) < 0.04)
m = np.max((ref["Jref"].std(2) / ref["J"])[[0, 2]], axis=0)
e = np.abs(d["full_Jm"].T / ref["Jref"].mean(2) - 1)
D.update(refSix=str((m < 1e-6).sum()), refFive=str((m < 1e-5).sum()), refBad=str((m > 1e-3).sum()), refNear=sci(np.median(m[near])),
         refFlowNear=sci(np.median(np.max(d["full_dJ"][near][:, [0, 2]], axis=1))), refMR=sci(np.median(e[0, ~near])), refMz=sci(np.median(e[2, ~near])))
for tag, fn in (("RfF", "refine_action_L48W20_n256"), ("RfFc", "refine_action_L48W20"), ("RfT", "refine_toy_n256"), ("RfTc", "refine_toy")):
    g = json.load(open(f"results/{fn}.json"))
    for lab, l in (("all", ""), ("far", "far"), ("near", "near")):
        for v, u in ((v, "B" if v == "before" else "A") for v in ("before", "refined") if f"{v} {lab}" in g):
            for q, x in zip(("JR", "Jz", "thR", "thp", "thz"), g[f"{v} {lab}"]):
                D[f"{tag}{u}{q}{l}"] = sci(x)
for tag, k in (("F", "fixed"), ("M", "matched")):
    g = json.load(open(f"results/oned_par_{k}.json"))
    D.update({f"par{tag}P": str(g["P"]), f"par{tag}toy": sci(g["toy"]), f"par{tag}held": sci(g["held"]), f"par{tag}heldmax": sci(g["heldmax"]),
              f"par{tag}dOm": sci(g["dOm"]), f"par{tag}dthe": sci(g["dthe"][0])})
    for q in ("dJ", "dth"):
        D[f"par{tag}{q}"], D[f"par{tag}{q}max"] = sci(g[q][0]), sci(g[q][1])
D["parTP"] = str(json.load(open("results/par_fixed_L48W20.json"))["P"])
g = json.load(open("results/refmap_action_L48W20.json"))
q = np.load("results/refmap_action_L48W20.npz")
D.update(mapdHf=sci(g["dH flow"][0]), mapdH=sci(g["dH refined"][0]), mapdHmax=sci(g["dH refined"][1]), mapgain="%.0f" % (g["dH flow"][0] / g["dH refined"][0]),
         mapround=sci(max(g["round J"][1], g["round theta"][1]), 0), mapsy=sci(g["sympl refinement 2.5e-05"][0]), mapsymax=sci(g["sympl refinement 6.25e-06"][1]), mapsyf=sci(g["sympl full 2.5e-05"][0]))
for l, u in (("all", ""), ("near", "near")):
    for k, x in zip(("JR", "Jz", "thR", "thp", "thz"), g[f"orbits {l}"]):
        D[f"map{k}{u}"] = sci(x)
t = json.load(open("results/toytable_test.json"))
D.update(tabs="%.2f" % t["seconds"][0], tabtoy=sci(t["table"][0]), tabtoyb=sci(t["rebuilt"][0]), tabdx=sci(t["dx"][0]), tabdxmax=sci(t["dx"][1]), tabsy=sci(t["sympl"][0]),
         tabround=sci(t["round"][1], 0), tabnodes=str(t["nodes"]), tabdeg=str(t["deg"]), tabterms=str(t["deg%d" % t["deg"]][0]), tabdD=sci(t["ddial"]))
g = json.load(open("results/evp_table.json"))
for v, u in (("toy", "T"), ("flow", "F"), ("refined", "R")):
    for q, x in zip(("JR", "Jz", "thR", "thp", "thz"), g[f"{v} all"]):
        D[f"parTt{u}{q}"] = sci(x)
for tag, k in (("Tf", "fixed"), ("Tr", "rebuilt")):
    g, l = json.load(open(f"results/evp_{k}.json")), json.load(open(f"results/par_{k}_L48W20.json"))["log"][-1]
    h, d = torch.load(f"results/par_{k}_held.pt"), np.load(f"results/evp_{k}.npz")
    D.update({f"par{tag}held": sci(l[3]), f"par{tag}heldmax": sci(l[5]), f"par{tag}H": "%.1f" % (l[1] / 3600), f"par{tag}toy": sci(np.median(h["toy"].numpy())),
              f"par{tag}near": str(g["nnear"]), f"par{tag}bad": str(int((d["refined_dJ"][:, [0, 2]].max(1) > 1e-3).sum())), f"par{tag}Om": sci(max(g["Om"]))})
    for v, t in (("toy", "T"), ("flow", "F"), ("refined", "R")):
        for q, x, y in zip(("JR", "Jz", "thR", "thp", "thz"), g[f"{v} all"], g[f"{v} far"]):
            D[f"par{tag}{t}{q}"], D[f"par{tag}{t}{q}far"] = sci(x), sci(y)
d = np.load("results/deltarule.npz")
D.update(drOO=sci(np.median(d["0.4, one"])), drOT=sci(np.median(d["0.4, torus"])), drTT=sci(np.median(d["fit, torus"])), drOOx=sci(d["0.4, one"].max()),
         drOTx=sci(d["0.4, torus"].max()), drTTx=sci(d["fit, torus"].max()), drlo="%.1f" % (8 * d["D"].min()), drhi="%.1f" % (8 * d["D"].max()))
d = np.load("results/lamdelta.npz")
D.update(ldD=sci(d["err"][0], 0), ldu=sci(d["err"][1], 0))
for i, q in enumerate("Mab"):
    r = 100 * (d["fit"][i].max(0) / d["fit"][i].min(0) - 1).max(1)
    D["ldD" + q], D["ldu" + q] = "%.0f" % r[0], "%.0f" % r[1]
g, d, e = json.load(open("results/resflag.json")), np.load("results/resflag.npz"), np.load("results/refmap_action_L48W20.npz")["orbits"][:, :2].max(1)
k = d["kap64"].min(0)
lim = 3e-4
assert (k[e > lim] < 5).all()
a = g["all"]
D.update(flagn=str(a["n"]), flagok=str(a["n"] - a["wrong"]), flagtrap=str(a["trapped"]), flagboxa="%.1f" % (100 * g["box"]["1:1"]), flagboxb="%.1f" % (100 * g["box"]["3:2"]),
         flagrange="%.0f" % (100 * a["kappa_range"]), flagswing="%.0f" % (100 * a["swing_err"]), flagsixT=str((k < 1).sum()), flagsixN=str((k < 5).sum()), flaglim=sci(lim, 0),
         flagfar=sci(np.median(e[k > 5])), flagfarmax=sci(e[k > 5].max()))
with open("writeup/numbers.tex", "w") as f:
    for k, v in D.items():
        f.write("\\newcommand{\\n%s}{%s}\n" % (k, v))
print(len(D), "numbers")
