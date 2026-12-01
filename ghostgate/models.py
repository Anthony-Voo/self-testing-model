"""PyTorch models: bidirectional message-passing GNN, trojan detector, trojan-inserting attacker policy."""
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .circuit import N_PAYLOAD_STYLES, N_TRIG_STYLES


def mlp(i, o, h=None):
    h = h or max(i, o)
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class GNN(nn.Module):
    """Residual message passing over the netlist DAG, aggregating fan-in and fan-out separately."""

    def __init__(self, in_dim, hid=64, layers=6):
        super().__init__()
        self.inp = mlp(in_dim, hid)
        self.msg = nn.ModuleList(mlp(3 * hid, hid) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(hid) for _ in range(layers))

    def forward(self, x, src, dst):
        n = x.size(0)
        h = self.inp(x)
        one = torch.ones(src.numel(), device=x.device)
        din = torch.zeros(n, device=x.device).index_add_(0, dst, one).clamp_(min=1)[:, None]
        dout = torch.zeros(n, device=x.device).index_add_(0, src, one).clamp_(min=1)[:, None]
        for msg, norm in zip(self.msg, self.norm):
            m_in = torch.zeros_like(h).index_add_(0, dst, h[src]) / din
            m_out = torch.zeros_like(h).index_add_(0, src, h[dst]) / dout
            h = norm(h + msg(torch.cat([h, m_in, m_out], -1)))
        return h


class Detector(nn.Module):
    """GNN detector: message passing over the netlist graph."""

    def __init__(self, in_dim, hid=64, layers=6):
        super().__init__()
        self.config = dict(in_dim=in_dim, hid=hid, layers=layers)
        self.enc = GNN(in_dim, hid, layers)
        self.head = mlp(hid, 1)

    def forward(self, x, src, dst, batch=None):
        """Per-node trojan logits. (`batch` is unused: the graph structure already separates circuits.)"""
        return self.head(self.enc(x, src, dst)).squeeze(-1)


class Attacker(nn.Module):
    """Chooses victim net, #trigger nets, trigger nets, trigger style and payload style."""
    K_MIN, K_MAX = 2, 8

    def __init__(self, in_dim, hid=64, layers=4):
        super().__init__()
        self.enc = GNN(in_dim, hid, layers)
        self.victim = mlp(hid, 1)
        self.trig = mlp(2 * hid, 1)
        self.k = nn.Linear(hid, self.K_MAX - self.K_MIN + 1)
        self.tstyle = nn.Linear(hid, N_TRIG_STYLES)
        self.pstyle = nn.Linear(hid, N_PAYLOAD_STYLES)

    def act(self, x, src, dst, victim_mask, allowed_fn, greedy=False):
        """allowed_fn(victim) -> bool tensor of nets usable as triggers (outside victim's fan-out cone).
        Returns (action dict or None, log_prob, entropy)."""
        h = self.enc(x, src, dst)
        g = h.mean(0)
        logp, ent = 0.0, 0.0

        def pick(logits):
            nonlocal logp, ent
            d = Categorical(logits=logits)
            a = logits.argmax() if greedy else d.sample()
            logp = logp + d.log_prob(a)
            ent = ent + d.entropy()
            return int(a)

        v = pick(self.victim(h).squeeze(-1).masked_fill(~victim_mask, -1e9))
        allowed = allowed_fn(v).clone()
        n_ok = int(allowed.sum())
        if n_ok < self.K_MIN:
            return None, logp, ent
        kl = self.k(g)
        ks = torch.arange(self.K_MIN, self.K_MAX + 1, device=x.device)
        k = self.K_MIN + pick(kl.masked_fill(ks > n_ok, -1e9))
        chosen = []
        for _ in range(k):
            ctx = h[v] + (h[chosen].mean(0) if chosen else 0)
            tl = self.trig(torch.cat([h, ctx.expand_as(h)], -1)).squeeze(-1)
            t = pick(tl.masked_fill(~allowed, -1e9))
            chosen.append(t)
            allowed[t] = False
        return dict(victim=v, triggers=chosen, trig_style=pick(self.tstyle(g)),
                    payload_style=pick(self.pstyle(g))), logp, ent
