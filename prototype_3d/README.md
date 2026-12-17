# Prototype: symplectic flow for 3D action-angle maps with the Staeckel toy

Not meant to be merged. **Start with [`writeup/main.pdf`](writeup/main.pdf)**: the theory (the parameter
term of the angle, the Lz lift), the 1D test, the 3D results, and what is left to do.

| file | what |
|---|---|
| `symflow.py` | flow layers, lift, closed-form Jacobian, Levenberg-Marquardt, action weights |
| `potential.py` | MWPotential2014 in torch, canonical coordinates |
| `toy.py`, `make_data.py` | Staeckel family (galpy), its inverse, training tori |
| `run_1d.py` | 1D test of the parameter term |
| `run_1d_params.py` | 1D, one flow for all disc masses, scale lengths and scale heights |
| `make_data_params.py`, `evaluate_params.py` | the same in 3D: tori in many discs, tests in unseen discs |
| `toytable.py` | the toy (Delta, u0, tori) as a smooth function of the disc's parameters, 0.15 s per disc |
| `refine.py` | first-order canonical refinement after the flow, orbit by orbit |
| `refmap.py` | the same refinement as a stored, exactly canonical map with an inverse |
| `resflag.py` | flags orbits trapped by a resonance, from one point and the stored table |
| `lamdelta.py` | the toy's focal length and reference curve as functions of the disc's parameters |
| `deltarule.py` | the toy's focal length and reference curve over the tori, and what following them gains |
| `train.py`, `evaluate.py`, `reference.py` | 3D training, tests on integrated orbits, independent actions |
| `backend_demo.py` | the whole 6D map in torch, differentiated |
| `figures.py`, `texnumbers.py` | figures and every number in the write-up, from `results/` |
| `slides/slides.pdf`, `slidefigs.py` | the slides and their figures |
| `rebuild.sh` | remakes numbers, figures, write-up and slides from `results/` |
| `h100_job.sh` | deep float64 run on a cluster |

Training needs only torch and numpy, because the toy's points are stored in `results/*.pt`:

    python train.py results/test --L 12 --W 20 --time 600                     # CPU
    python train.py results/test --L 48 --W 20 --jac32 --chunk 65536 --device cuda

Everything that evaluates the toy needs galpy with `actionAngleStaeckelInverse`: branch `staeckel-inverse-quintic`,
or `v2` for `backend_demo.py`. The first use builds the toy family and caches it in `results/family.pkl`.
