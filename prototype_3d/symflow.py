"""Symplectic ridge-shear flow, conditional on L_z, with its exact 6D lift.

Meridional coordinates are dimensionless: X = (X_1, .., X_n), p = (p_1, .., p_n),
the LAST degree of freedom being the vertical one, in which the flow is exactly
mirror symmetric.  (n = 1: the 1D vertical problem; n = 2: (R, z).)

Layer l has the generator (time-one Hamiltonian)

    G(X, P, Lz) = Lz g(Y, ell),   P = Lz p,   ell = (ln Lz - m)/h
    Y_i = cos(alpha_i) X_i + sin(alpha_i)/s_i p_i        (commuting: {Y_i,Y_j}=0)
    g   = sum_k a_k [lncosh(w_k.Y + c_k ell + b_k) + lncosh(w_k.MY + c_k ell + b_k)]

with M the mirror of the last component.  Y and g are constant along the flow
of G, so the time-one map is explicit and its inverse is the opposite sign:

    X_i += sin(alpha_i)/s_i g_i ,   p_i -= cos(alpha_i) g_i ,  g_i = dg/dY_i
    phi += dG/dLz = g + g_ell/h - pbar . dg/dp ,  pbar the mid-step momentum.

alpha = 0, pi/2 are the kick and drift shears of the paper; general alpha are
the same shears in a rotated frame, and the alpha are trained with the rest.
The phi line is the lift to 6D.

Parameters lam of the potential enter like ell, as further inputs c'.lam/h' of
the ridges (widen).  They are constants of the motion with no conjugate
coordinate, so they need no lift.  Wherever Lz is an argument it can then be the
array (N, 1 + n_lam) with the columns Lz, lam.
"""
import math
import torch

torch.set_default_dtype(torch.float64)


def lncosh(u):
    a = u.abs()
    return a + torch.log1p(torch.exp(-2 * a)) - math.log(2.0)


class Flow:
    def __init__(self, L, W, n, s, wscale, cond=True, lz=(0.0, 1.0), seed=0,
                 a0=1e-4, device="cpu", frames="rotated"):
        """s: (n,) p/X scale per dof; wscale: [(lo, hi)]*n log-uniform |w_i|"""
        g = torch.Generator().manual_seed(seed)
        self.L, self.W, self.n, self.cond, self.lz = L, W, n, cond, lz
        self.s = torch.as_tensor(s, dtype=torch.float64)
        if frames == "rotated":  # low-discrepancy angles in (0, pi)^n
            gold = torch.tensor([0.7548776662466927, 0.5698402909980532])[:n]
            al = math.pi * ((torch.arange(1, L + 1)[:, None] * gold + 0.5) % 1.0)
        else:  # the paper's alternating drift/kick shears
            al = (math.pi / 2) * ((torch.arange(L) + 1) % 2)[:, None].repeat(1, n)
        a = a0 * torch.randn(L, W, 1, generator=g)
        w = torch.stack([torch.exp(math.log(lo) + (math.log(hi / lo)) *
                                   torch.rand(L, W, generator=g)) for lo, hi in wscale], -1)
        w = w * torch.sign(torch.randn(L, W, n, generator=g))
        b = 2.0 * torch.randn(L, W, 1, generator=g)
        c = 0.5 * torch.randn(L, W, 1, generator=g)
        units = torch.cat([a, b, w] + ([c] if cond else []), -1)  # (L, W, q)
        self.q = units.shape[-1]
        # all parameters in one vector: the units, then the frame angles
        self.theta = torch.cat([units.reshape(-1), al.reshape(-1)])
        self.train_frames = frames == "rotated"
        self.to(device)

    def to(self, device):
        self.device = device
        for k in ("s", "theta"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    @property
    def P(self):
        return self.theta.numel()

    def unpack(self, theta=None):
        t = self.theta if theta is None else theta
        m = self.L * self.W * self.q
        al = t[m:].reshape(self.L, self.n)
        return t[:m].reshape(self.L, self.W, self.q), torch.cos(al), torch.sin(al) / self.s

    def ell(self, Lz):
        """the conditioning inputs (N, 1 + n_lam)"""
        if Lz.ndim == 1:
            return ((torch.log(Lz) - self.lz[0]) / self.lz[1])[:, None]
        hp = torch.as_tensor(self.hp, dtype=Lz.dtype, device=Lz.device)
        return torch.cat([(torch.log(Lz[:, :1]) - self.lz[0]) / self.lz[1], Lz[:, 1:] / hp], 1)

    hp = ()  # scales of the potential's parameters

    def widen(self, hp):
        """add inputs for len(hp) parameters of the potential, with zero weight"""
        m = self.L * self.W * self.q
        t = self.theta[:m].reshape(self.L, self.W, self.q)
        t = torch.cat([t, torch.zeros(self.L, self.W, len(hp), dtype=t.dtype, device=t.device)], -1)
        self.theta = torch.cat([t.reshape(-1), self.theta[m:]])
        self.q, self.hp = self.q + len(hp), (*self.hp, *hp)
        return self

    def _arg(self, l, th, Y, ell):
        t = th[l]
        n = self.n
        u = t[:, 1] + (Y[:, : n - 1] @ t[:, 2 : n + 1].T if n > 1 else 0.0)
        if self.cond:
            u = u + ell @ t[:, n + 2 :].T
        z = Y[:, n - 1 : n] * t[:, n + 1]
        return u + z, u - z

    def apply(self, X, p, Lz, phi=None, theta=None, inverse=False):
        """the map (or its inverse); returns X, p, phi (None if phi is None)"""
        th, CS, SN = self.unpack(theta)
        n, ell, sg = self.n, self.ell(Lz), (-1.0 if inverse else 1.0)
        for l in (range(self.L - 1, -1, -1) if inverse else range(self.L)):
            a, w = th[l][:, 0], th[l][:, 2 : n + 2]
            cs, sn = CS[l], SN[l]
            up, um = self._arg(l, th, cs * X + sn * p, ell)
            Tp, Tm = torch.tanh(up), torch.tanh(um)
            gs, gd = (Tp + Tm) @ (a[:, None] * w), (Tp - Tm) @ (a[:, None] * w)
            gY = torch.cat([gs[:, : n - 1], gd[:, n - 1 :]], -1)
            pn = p - sg * cs * gY
            if phi is not None:
                gval = (lncosh(up) + lncosh(um)) @ a
                gl = ((Tp + Tm) @ (a * th[l][:, n + 2])) / self.lz[1] if self.cond else 0.0
                phi = phi + sg * (gval + gl - (0.5 * (p + pn) * sn * gY).sum(-1))
            X, p = X + sg * sn * gY, pn
        return X, p, phi

    def jacobian(self, X, p, Lz, cot):
        """per-point gradient of a scalar K(X_out, p_out) with respect to all
        parameters, (N, P); cot(X, p) -> K, dK/dX, dK/dp.  Closed form."""
        n, ell = self.n, self.ell(Lz)
        th, CS, SN = self.unpack()
        st = []
        for l in range(self.L):
            a, w = th[l][:, 0], th[l][:, 2 : n + 2]
            Y = CS[l] * X + SN[l] * p
            dY = -SN[l] * self.s * X + CS[l] / self.s * p  # dY/dalpha
            up, um = self._arg(l, th, Y, ell)
            Tp, Tm = torch.tanh(up), torch.tanh(um)
            gs, gd = (Tp + Tm) @ (a[:, None] * w), (Tp - Tm) @ (a[:, None] * w)
            gY = torch.cat([gs[:, : n - 1], gd[:, n - 1 :]], -1)
            X, p = X + SN[l] * gY, p - CS[l] * gY
            st.append((Y, dY, gY, Tp, Tm))
        K, lX, lp = cot(X, p)
        sgn = torch.ones(n, device=X.device, dtype=X.dtype)
        sgn[-1] = -1.0
        J = torch.empty(len(X), self.L, *th.shape[1:], device=X.device, dtype=X.dtype)
        Ja = torch.zeros(len(X), self.L, n, device=X.device, dtype=X.dtype)
        for l in range(self.L - 1, -1, -1):
            a, w = th[l][:, 0], th[l][:, 2 : n + 2]
            Y, dY, gY, Tp, Tm = st[l]
            mu = SN[l] * lX - CS[l] * lp
            mp, mm = mu @ w.T, (mu * sgn) @ w.T
            Sp, Sm = mp * (1 - Tp * Tp), mm * (1 - Tm * Tm)
            J[:, l, :, 0] = mp * Tp + mm * Tm
            J[:, l, :, 1] = a * (Sp + Sm)
            if self.cond:
                J[:, l, :, n + 2 :] = ell[:, None, :] * J[:, l, :, 1:2]
            h = torch.empty_like(mu)
            for i in range(n):
                e = -1.0 if i == n - 1 else 1.0
                SS = a * (Sp + e * Sm)
                J[:, l, :, 2 + i] = a * mu[:, i : i + 1] * (Tp + e * Tm) + SS * Y[:, i : i + 1]
                h[:, i] = SS @ w[:, i]
            if self.train_frames:
                Ja[:, l] = (CS[l] / self.s * lX + SN[l] * self.s * lp) * gY + h * dY
            lX, lp = lX + CS[l] * h, lp + SN[l] * h
        return K, torch.cat([J.reshape(len(X), -1), Ja.reshape(len(X), -1)], 1)

    def grow(self, n, seed=100, wscale=((1.0, 8.0), (2.0, 40.0)), a0=1e-6):
        """append n new layers at the output end, close to the identity"""
        new = Flow(n, self.W, self.n, self.s.cpu(), wscale, cond=self.cond, lz=self.lz, seed=seed, a0=a0)
        m, k = self.L * self.W * self.q, n * self.W * self.q
        t = new.theta.to(self.device)
        al = math.pi * torch.rand(n, self.n, generator=torch.Generator().manual_seed(seed)).to(self.device)
        self.theta = torch.cat([self.theta[:m], t[:k], self.theta[m:], al.reshape(-1)])
        self.L += n
        return self

    def state(self):
        return dict(hp=self.hp, L=self.L, W=self.W, n=self.n, cond=self.cond, lz=self.lz,
                    q=self.q,
                    train_frames=self.train_frames, s=self.s.cpu(), theta=self.theta.cpu())

    @classmethod
    def load(cls, st, device="cpu"):
        f = cls.__new__(cls)
        f.__dict__.update(st)
        return f.to(device)


class LM:
    """Levenberg-Marquardt with geodesic acceleration on the energy variance.

    Points are grouped in tori: arrays (NJ*Nth, ...) ordered torus by torus.
    residual r = (K - <K>_torus)/Eref/sqrt(N)."""

    def __init__(self, flow, X, p, Lz, Eref, Nth, target, chunk=20000, jac_dtype=torch.float64,
                 weight=None):
        """weight (NJ, Nth//2 + 1): factors of the residual's harmonics along
        the angle lattice (action_weight); None is the plain energy variance"""
        self.weight, self.block = weight, 512
        self.f, self.X, self.p, self.Lz, self.Nth, self.tg = flow, X, p, Lz, Nth, target
        self.Eref = Eref
        self.chunk = max(1, chunk // Nth) * Nth
        self.lam, self.N, self.jd = 1e-3, len(X), jac_dtype

    def _filter(self, r, i):
        """apply the harmonic weights to r, (tori, Nth, ...), from torus i on"""
        if self.weight is None:
            return r
        w = self.weight[i : i + len(r)].to(r.dtype)
        w = w.reshape(*w.shape, *([1] * (r.ndim - 2)))
        return torch.fft.irfft(torch.fft.rfft(r, dim=1) * w, n=self.Nth, dim=1)

    def _res(self, K, Eref, i=0):
        K = K.reshape(-1, self.Nth)
        r = (K - K.mean(1, keepdim=True)) / Eref[:, None]
        return self._filter(r, i).reshape(-1) / math.sqrt(self.N)

    def residual(self, theta=None):
        out = []
        for i in range(0, self.N, self.chunk):
            s = slice(i, i + self.chunk)
            X, p, _ = self.f.apply(self.X[s], self.p[s], self.Lz[s], theta=theta)
            K = self.tg.K(X, p, self.Lz[s])
            out.append(self._res(K, self.Eref[i // self.Nth : (i + self.chunk) // self.Nth], i // self.Nth))
        return torch.cat(out)

    def normal(self, r):
        """J^T J and J^T r; with jac_dtype = float32 the per-point Jacobian and
        the product are single precision (r, and the acceptance test, are not)"""
        P, jd = self.f.P, self.jd
        A = torch.zeros(P, P, device=self.X.device)
        g = torch.zeros(P, device=self.X.device)
        f = Flow.__new__(Flow)
        f.__dict__.update(self.f.__dict__)
        f.theta, f.s = f.theta.to(jd), f.s.to(jd)
        for i in range(0, self.N, self.chunk):
            s = slice(i, i + self.chunk)
            E = self.Eref[i // self.Nth : (i + self.chunk) // self.Nth].to(jd)
            Lz = self.Lz[s]
            _, J = f.jacobian(self.X[s].to(jd), self.p[s].to(jd), Lz.to(jd),
                              lambda X, p: [t.to(jd) for t in self.tg.K(X.double(), p.double(), Lz, grad=True)])
            J = J.reshape(-1, self.Nth, P)
            J = J - J.mean(1, keepdim=True)
            J *= 1 / (E[:, None, None] * math.sqrt(self.N))
            if self.weight is not None:  # in blocks: the FFT needs memory
                for j in range(0, len(J), 16):
                    J[j : j + 16] = self._filter(J[j : j + 16], i // self.Nth + j)
            J = J.reshape(-1, P)
            rr = r[s].to(jd)
            # single-precision products in short blocks, summed in double: the
            # round-off of a long one makes J^T J indefinite at small damping
            b = self.block if jd == torch.float32 else len(J)
            for j in range(0, len(J), b):
                g += (J[j : j + b].T @ rr[j : j + b]).double()
                A += (J[j : j + b].T @ J[j : j + b]).double()
        return A, g

    def step(self, geodesic=True, max_try=12):
        r0 = self.residual()
        L0 = float(r0 @ r0)
        A, g = self.normal(r0)
        D = torch.diagonal(A).clone()
        D = D + 1e-12 * D.max()
        for _ in range(max_try):
            M = A.clone()
            M.diagonal().add_(self.lam * D)
            C, info = torch.linalg.cholesky_ex(M)
            if int(info) == 0:
                d = -torch.cholesky_solve(g[:, None], C)[:, 0]
                cand = [d]
                if geodesic:
                    h = 0.1
                    rp = self.residual(self.f.theta + h * d)
                    # r(t+hd) = r + h Jd + h^2/2 rdd ;  J^T rdd needs Jd: use -h sample
                    rm = self.residual(self.f.theta - h * d)
                    rdd = (rp - 2 * r0 + rm) / h**2
                    acc = -torch.cholesky_solve(self.jtv(rdd)[:, None], C)[:, 0]
                    if 2 * torch.sqrt((D * acc * acc).sum() / (D * d * d).sum()) <= 0.75:
                        cand.insert(0, d + 0.5 * acc)
                for dd in cand:
                    th = self.f.theta + dd
                    r = self.residual(th)
                    L1 = float(r @ r)
                    if math.isfinite(L1) and L1 < L0:
                        self.f.theta = th
                        self.lam = max(self.lam / 3, 1e-15)
                        return L1, True
            self.lam *= 4
        return L0, False

    @torch.enable_grad()
    def jtv(self, v):
        """J^T v by reverse mode (v a residual-shaped vector)"""
        th = self.f.theta.detach().clone().requires_grad_(True)
        tot = torch.zeros_like(th)
        for i in range(0, self.N, self.chunk):
            s = slice(i, i + self.chunk)
            X, p, _ = self.f.apply(self.X[s], self.p[s], self.Lz[s], theta=th)
            K, kX, kp = self.tg.K(X.detach(), p.detach(), self.Lz[s], grad=True)
            E = self.Eref[i // self.Nth : (i + self.chunk) // self.Nth]
            vv = self._filter(v[s].reshape(-1, self.Nth), i // self.Nth)
            vv = ((vv - vv.mean(1, keepdim=True)) / E[:, None]).reshape(-1, 1) / math.sqrt(self.N)
            tot += torch.autograd.grad((X * (vv * kX)).sum() + (p * (vv * kp)).sum(), th)[0]
        return tot.reshape(-1).detach()


def action_weight(Om_R, Om_z, Nth, gen, eps=0.1, kmax=64):
    """Weights that turn the energy residual into the action error (Eq. 7 of the
    draft): f_k = |k| Om_R / max(|k.Om|, eps Om_R), for the harmonics k = (a, 2b)
    on the lattice theta_R = 2 pi i/n, theta_z = pi gen i/n, on which k has the
    index m = a + b gen mod n; each m stands for its k of smallest |k|."""
    best = {}
    for a in range(-kmax, kmax + 1):
        for b in range(-kmax // 2, kmax // 2 + 1):
            m, q = (a + b * gen) % Nth, a * a + 4 * b * b
            if m <= Nth // 2 and (m not in best or q < best[m][0]):
                best[m] = (q, a, 2 * b)
    k = torch.tensor([best[m][1:] for m in range(Nth // 2 + 1)], dtype=torch.float64, device=Om_R.device)
    kO = (k[:, 0] * Om_R[:, None] + k[:, 1] * Om_z[:, None]).abs()
    f = torch.sqrt((k**2).sum(1)) * Om_R[:, None] / torch.maximum(kO, eps * Om_R[:, None])
    f[:, 0] = 0.0
    return f
