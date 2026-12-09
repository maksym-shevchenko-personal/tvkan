"""TVS-KAN, variant A: a KAN whose EDGES are built by tensor voting between its nodes.

Every node (inputs, hidden, outputs) is a token in a 2-D latent space: depth fixed at its layer index, a learnable
height (nodes of one layer repel each other, so positions cannot collapse) and a learnable
2-D orientation tensor, stored as a spin-2 number z (|z| <= 1): |z| = stick strength (a directed 'flow'),
1 - |z| = ball part (connect in all directions), arg(z)/2 = flow direction u.
Edge i -> j (consecutive layers) gets a vote from the geometry of the pair:
    g_ij = exp(-s^2 / sigma^2) * a_i(d) * a_j(d),   a_n(d) = (1 - |z_n|) + |z_n| (d_hat . u_n)^(2m)
i.e. a classical ball/stick voting field, symmetric in sender and receiver. The edge function is
    phi_ij(x) = g_ij * (spline_ij(x) + w_ij silu(x))        (variant A: voting sets structure, splines set shape)
Tensor annealing: sigma shrinks and the stick sharpness m grows during training, so a dense ball-like
network turns into a sparse, oriented one. Saliency of an edge = g_ij times the spread of its function."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Spline(nn.Module):
    """Per-edge cubic B-splines on [-1, 1] (tanh-squashed input) + SiLU base, no summation (returns per-edge)."""

    def __init__(self, d_in, d_out, grid=5, order=3, squash="tanh"):
        super().__init__()
        self.squash = squash
        self.register_buffer("rng", torch.ones(d_in))        # half-width of the data range per input ("range" mode)
        h = 2.0 / grid
        self.register_buffer("g", torch.arange(-order, grid + order + 1) * h - 1.0)
        self.order = order
        self.coef = nn.Parameter(torch.randn(d_out, d_in, grid + order) * 0.1)
        self.base = nn.Parameter(torch.randn(d_out, d_in) / math.sqrt(d_in))

    def basis(self, x):
        g = self.g; x = x.unsqueeze(-1)
        b = ((x >= g[:-1]) & (x < g[1:])).to(x.dtype)
        for p in range(1, self.order + 1):
            b = (x - g[:-(p + 1)]) / (g[p:-1] - g[:-(p + 1)]) * b[..., :-1] + (g[p + 1:] - x) / (g[p + 1:] - g[1:-p]) * b[..., 1:]
        return b

    def edges(self, x):                                   # x (B, d_in) -> (B, d_out, d_in)
        if self.squash == "tanh":
            x = torch.tanh(x)
            return torch.einsum("bin,oin->boi", self.basis(x), self.coef) + F.silu(x)[:, None, :] * self.base[None]
        # "range": spline grid spans the data range of each input (pykan-like); no squashing, base acts on x itself
        return torch.einsum("bin,oin->boi", self.basis(x / self.rng), self.coef) + F.silu(x)[:, None, :] * self.base[None]

    @torch.no_grad()
    def set_range(self, x, rate=1.0):
        r = x.abs().max(0).values.clamp_min(1e-3) * 1.05
        self.rng.mul_(1 - rate).add_(rate * r)


class Cheb(nn.Module):
    """Per-edge Chebyshev polynomials T_0..T_deg on tanh(x) (ChebyKAN-style edges), same interface as Spline."""

    def __init__(self, d_in, d_out, deg=5):
        super().__init__()
        self.deg = deg
        self.coef = nn.Parameter(torch.randn(d_out, d_in, deg + 1) / (d_in * (deg + 1)) ** 0.5)
        self.base = nn.Parameter(torch.zeros(d_out, d_in))

    def edges(self, x):
        x = torch.tanh(x)
        T = [torch.ones_like(x), x]
        for k in range(2, self.deg + 1):
            T.append(2 * x * T[-1] - T[-2])
        return torch.einsum("bin,oin->boi", torch.stack(T[:self.deg + 1], -1), self.coef)


class TVSKAN(nn.Module):
    def __init__(self, widths, grid=5, seed=0, spread=1.0, init="linspace", basis="spline", voting=True, squash="tanh", sal_mode="layer"):
        super().__init__()
        self.sal_mode = sal_mode
        import os as _os
        self.tens_w, self.nms_w = _os.environ.get("TENS", "attr"), _os.environ.get("NMS", "attr")
        self.voting = voting
        g = torch.Generator().manual_seed(seed)
        self.widths = widths
        mk = (lambda a, b: Spline(a, b, grid, squash=squash)) if basis == "spline" else (lambda a, b: Cheb(a, b))
        self.squash = squash
        self.layers = nn.ModuleList([mk(widths[l], widths[l + 1]) for l in range(len(widths) - 1)])
        self.pos = nn.ParameterList()
        for l, w in enumerate(widths):
            half = max(spread, 0.4 * (w - 1) / 2)          # never closer than the repulsion radius
            y = torch.linspace(-half, half, w) if w > 1 else torch.zeros(1)
            if init == "permuted" and 0 < l < len(widths) - 1:
                y = y[torch.randperm(w, generator=g)]
            elif init == "random" and 0 < l < len(widths) - 1:
                y = torch.sort((torch.rand(w, generator=g) * 2 - 1) * half).values
            self.pos.append(nn.Parameter(y + 0.05 * torch.randn(w, generator=g)))   # learnable height; depth fixed at l
            self.register_buffer(f"zbuf{l}", torch.zeros(w, dtype=torch.cfloat))  # node tensor, accumulated from votes
            self.register_buffer(f"gam{l}", torch.ones(w))                          # non-maximum suppression factor
        self.sigma, self.m, self.q = 3.0, 0.0, 0.0         # set by the annealing schedule (q = NMS sharpness)
        self.nms_r = 1.0
        self.bias = nn.Parameter(torch.zeros(widths[-1]))

    def z(self, l):
        return getattr(self, f"zbuf{l}")

    @torch.no_grad()
    def accumulate(self, x, rate=0.2):
        """Tensor voting proper: each node's tensor = saliency-weighted sum of the directions of its edges
        (incoming and outgoing; a line has no sign, so spin-2). Coherent useful edges -> stick; spread -> ball."""
        # what weights the node tensors (TENS) and the NMS node score (NMS): raw edge saliency or attribution
        sal = self.saliency(x, normalise=False)
        if self.sal_mode == "attr":
            Ea, Nn = self.attribution(x)
            if self.tens_w == "attr":
                sal = Ea
        acc = [torch.zeros(w, dtype=torch.cfloat) for w in self.widths]
        wsum = [torch.zeros(w) for w in self.widths]
        wout = [torch.zeros(w) for w in self.widths]           # downstream saliency of each node
        for l, s in enumerate(sal):
            dy = self.pos[l + 1][:, None] - self.pos[l][None, :]
            e2 = (torch.complex(torch.ones_like(dy), dy) / torch.sqrt(1 + dy ** 2)) ** 2      # direction of edge line
            acc[l] += (s * e2).sum(0); wsum[l] += s.sum(0)
            acc[l + 1] += (s * e2).sum(1); wsum[l + 1] += s.sum(1)
            wout[l] += s.sum(0)
        for l in range(len(self.widths)):
            znew = acc[l] / wsum[l].clamp_min(1e-12)                  # |z| = coherence in [0, 1]
            buf = getattr(self, f"zbuf{l}")
            buf.mul_(1 - rate).add_(rate * znew)
        # non-maximum suppression among hidden nodes: node saliency S = saliency of its OUTGOING edges
        # (what it contributes downstream);
        # a node keeps (S / local max of S within nms_r in latent height)^q, so near-duplicates fade
        for l in range(1, len(self.widths) - 1):
            S = Nn[l] if (self.sal_mode == "attr" and self.nms_w == "attr") else wout[l]
            y = self.pos[l]
            w = torch.exp(-((y[:, None] - y[None, :]) / self.nms_r) ** 2)
            M = (w * S[None, :]).max(1).values.clamp_min(1e-12)
            g = (S / M).clamp(max=1.0) ** self.q if self.q > 0 else torch.ones_like(S)
            gb = getattr(self, f"gam{l}")
            gb.mul_(1 - rate).add_(rate * g)

    def votes(self, l):
        """g (d_out, d_in) for the edges from layer l to l+1."""
        if not self.voting:
            g = torch.ones(self.widths[l + 1], self.widths[l])
            return g
        pi = torch.stack([torch.full_like(self.pos[l], float(l)), self.pos[l]], 1)
        pj = torch.stack([torch.full_like(self.pos[l + 1], float(l + 1)), self.pos[l + 1]], 1)
        d = pj[:, None, :] - pi[None, :, :]                # (out, in, 2)
        s = d.norm(dim=-1).clamp_min(1e-6); dh = d / s[..., None]
        def align(z, which):
            st = z.abs(); u = torch.angle(z) / 2
            uu = torch.stack([torch.cos(u), torch.sin(u)], -1)
            c = (dh * (uu[None, :, :] if which == "in" else uu[:, None, :])).sum(-1)
            stn = st[None, :] if which == "in" else st[:, None]
            return (1 - stn) + stn * c.pow(2).pow(self.m) if self.m > 0 else torch.ones_like(c)
        gi, gj = getattr(self, f"gam{l}"), getattr(self, f"gam{l + 1}")
        return torch.exp(-(s / self.sigma) ** 2) * align(self.z(l), "in") * align(self.z(l + 1), "out") * gi[None, :] * gj[:, None]

    @torch.no_grad()
    def to_range(self, x, n=256):
        """Phase switch: re-express every spline edge of a 'tanh' model on a grid spanning the data range of its
        input (squash='range'), by least squares on n points per input; the graph (votes, masks) is unchanged."""
        h = x
        for l, layer in enumerate(self.layers):
            if not hasattr(layer, "set_range") or layer.squash == "range":
                e = layer.edges(h); gv = self.votes(l) * getattr(self, f"mask{l}", torch.ones_like(self.votes(l))); h = (e * gv[None]).sum(-1); continue
            lo, hi = h.min(0).values, h.max(0).values
            grid = torch.stack([torch.linspace(float(a), float(b), n) for a, b in zip(lo, hi)], 1)   # (n, d_in)
            old = layer.edges(grid)                                                                # (n, d_out, d_in)
            layer.squash = "range"; layer.set_range(h)
            B = layer.basis(grid / layer.rng)                                                       # (n, d_in, nb)
            S = F.silu(grid)                                                                       # (n, d_in)
            for i in range(grid.shape[1]):
                A = torch.cat([B[:, i, :], S[:, i:i + 1]], 1)                                      # (n, nb+1)
                sol = torch.linalg.lstsq(A, old[:, :, i]).solution                                  # (nb+1, d_out)
                layer.coef.data[:, i, :] = sol[:-1].T; layer.base.data[:, i] = sol[-1]
            e = layer.edges(h); gv = self.votes(l) * getattr(self, f"mask{l}", torch.ones_like(self.votes(l))); h = (e * gv[None]).sum(-1)
        self.squash = "range"

    @torch.no_grad()
    def update_ranges(self, x, rate=1.0):
        """'range' mode: re-fit every layer's spline grid to the current spread of its inputs."""
        for l, layer in enumerate(self.layers):
            if hasattr(layer, "set_range"):
                layer.set_range(x, rate)
            e = layer.edges(x); gv = self.votes(l)
            if hasattr(self, f"mask{l}"): gv = gv * getattr(self, f"mask{l}")
            x = (e * gv[None]).sum(-1)

    def wire_cost(self, x):
        """BIMT-style wiring cost: sum over edges of (edge length) x (edge strength = mean |phi_ij| over data)."""
        c = 0
        for l, layer in enumerate(self.layers):
            e = layer.edges(x)
            if hasattr(self, f"mask{l}"):
                e = e * getattr(self, f"mask{l}")[None]
            strength = e.abs().mean(0)
            dy = self.pos[l + 1][:, None] - self.pos[l][None, :]
            c = c + (strength * torch.sqrt(1 + dy ** 2)).sum()
            x = e.sum(-1)
        return c

    def repulsion(self, r=0.35):
        """Tokens occupy space: nodes of one layer may not sit on top of each other."""
        e = 0
        for y in self.pos:
            if len(y) > 1:
                d = y[:, None] - y[None, :]
                e = e + (torch.exp(-(d / r) ** 2).sum() - len(y)) / 2
        return e

    def forward(self, x):
        for l, layer in enumerate(self.layers):
            e = layer.edges(x)                             # (B, out, in)
            gv = self.votes(l)
            if hasattr(self, f"mask{l}"):
                gv = gv * getattr(self, f"mask{l}")
            x = (e * gv[None]).sum(-1)
        return x + self.bias

    def prune(self, x, thr=0.05):
        """Freeze the structure: edges below thr of the layer's max saliency (sal_mode 'layer') or below thr of
        the output they serve (sal_mode 'attr') are removed for good."""
        sal = self.attribution(x)[0] if self.sal_mode == "attr" else self.saliency(x)
        for l, s in enumerate(sal):
            self.register_buffer(f"mask{l}", (s > thr).float())

    @torch.no_grad()
    def attribution(self, x):
        """Scale-invariant edge importance. Each output gets total importance 1; going backwards, a node's
        importance is split over its incoming edges in proportion to their spread (std over data) of
        vote x edge function. Edge score = max over outputs, so an edge survives if it matters to ANY
        output, however small that output's scale. Returns (edge scores per layer, node scores per layer)."""
        A = []
        for l, layer in enumerate(self.layers):
            e = layer.edges(x); gv = self.votes(l)
            if hasattr(self, f"mask{l}"):
                gv = gv * getattr(self, f"mask{l}")
            A.append(gv * e.std(0))                               # (out, in)
            x = (e * gv[None]).sum(-1)
        K = self.widths[-1]
        s = torch.eye(K)                                          # (K, width of current layer)
        E, N = [None] * len(A), [None] * (len(A) + 1)
        N[-1] = s.max(0).values
        for l in range(len(A) - 1, -1, -1):
            frac = A[l] / A[l].sum(1, keepdim=True).clamp_min(1e-12)     # share of node j's input spread
            Ek = s[:, :, None] * frac[None]                               # (K, out, in)
            E[l] = Ek.max(0).values
            s = Ek.sum(1)                                                 # (K, in)
            N[l] = s.max(0).values
        return E, N

    @torch.no_grad()
    def merge_nodes(self, x, corr=0.995):
        """Collinear hidden nodes carry the same feature: keep the one more important to the outputs and cut the
        other (all its incoming and outgoing edges); the refit re-routes the outgoing functions through the survivor."""
        merged = 0
        for l in range(1, len(self.widths) - 1):
            h = x
            for k in range(l):
                e = self.layers[k].edges(h); gv = self.votes(k) * getattr(self, f"mask{k}", 1.0); h = (e * gv[None]).sum(-1)
            _, N = self.attribution(x)
            alive = (getattr(self, f"mask{l - 1}").sum(1) > 0) & (getattr(self, f"mask{l}").sum(0) > 0)
            idx = [int(i) for i in torch.nonzero(alive)[:, 0]]
            idx.sort(key=lambda i: -float(N[l][i]))
            hc = h - h.mean(0); hs = hc / hc.norm(dim=0).clamp_min(1e-12)
            keep = []
            for i in idx:
                if any(abs(float((hs[:, i] * hs[:, k]).sum())) > corr for k in keep):
                    getattr(self, f"mask{l - 1}")[i, :] = 0; getattr(self, f"mask{l}")[:, i] = 0; merged += 1
                else:
                    keep.append(i)
        return merged

    @torch.no_grad()
    def bake(self):
        """End of structure search: absorb each edge's vote into its own function (coef, base x vote) and switch
        voting off, so the frozen graph is just the mask. Edges re-enabled later (node merging) can then learn;
        under a near-zero vote they could not."""
        for l, layer in enumerate(self.layers):
            g = self.votes(l)
            layer.coef.mul_(g[..., None]); layer.base.mul_(g)
        self.voting = False

    def saliency(self, x, normalise=True):
        """Edge saliency = vote x std of the edge function over data (normalised per layer by default)."""
        out = []
        with torch.no_grad():
            for l, layer in enumerate(self.layers):
                e = layer.edges(x); gv = self.votes(l)
                if hasattr(self, f"mask{l}"):
                    gv = gv * getattr(self, f"mask{l}")
                sal = gv * e.std(0)
                out.append(sal / sal.max().clamp_min(1e-12) if normalise else sal)
                x = (e * gv[None]).sum(-1)
        return out
