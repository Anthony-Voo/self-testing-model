"""Shared helpers for sequence models (CNN, RNN) that read a netlist as an ordered list of gates.

Fairness rules, so a CNN/RNN is compared with the GNN on equal terms:
  * Same per-gate features (circuit.features) plus a 1-hop wiring summary, because a sequence
    model otherwise cannot know what a gate is connected to. The GNN gets more than one hop
    by message passing; the CNN gets context from neighbouring positions; the RNN from memory.
  * Gates are ordered topologically by logic depth. Ties are broken randomly while training and
    by a fixed function of the gate's (wiring-aware) representation at test time: never by gate number, because
    inserted trojan gates have the highest numbers and that would leak the answer.
"""
import torch

from . import circuit as C

DEPTH_COL = C.NUM_TYPES + 5
SUMMARY_MULT = 5  # summary width = 5 x NUM_FEATURES
_TIE_W = {}


def _tie_weights(d, device):
    if d not in _TIE_W:
        _TIE_W[d] = torch.randn(d, generator=torch.Generator().manual_seed(1234))
    return _TIE_W[d].to(device)


def local_summary(x, src, dst):
    """[own features | mean, max of fan-in features | mean, max of fan-out features]."""
    n, f = x.shape

    def agg(to, frm):
        ones = torch.ones(to.numel(), device=x.device)
        cnt = torch.zeros(n, device=x.device).index_add_(0, to, ones)
        mean = torch.zeros(n, f, device=x.device).index_add_(0, to, x[frm]) / cnt.clamp(min=1)[:, None]
        mx = torch.full((n, f), -1e4, device=x.device).scatter_reduce(0, to[:, None].expand(-1, f), x[frm], "amax")
        mx = torch.where(cnt[:, None] > 0, mx, torch.zeros_like(mx))
        return mean, mx

    fi_mean, fi_max = agg(dst, src)
    fo_mean, fo_max = agg(src, dst)
    return torch.cat([x, fi_mean, fi_max, fo_mean, fo_max], -1)


def to_sequences(h, x, batch, random_ties):
    """Pack node rows `h` into [B, L, D] sequences in topological order. Returns (seq, mask, idx)
    where idx=(order, b, pos) maps back with from_sequences()."""
    if batch is None:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    n = x.size(0)
    B = int(batch.max()) + 1 if n else 1
    tie = torch.rand(n, device=x.device) if random_ties else h.detach() @ _tie_weights(h.size(-1), x.device)
    order = torch.argsort(tie)
    order = order[torch.argsort(x[order, DEPTH_COL], stable=True)]
    order = order[torch.argsort(batch[order], stable=True)]
    counts = torch.bincount(batch, minlength=B)
    starts = torch.cumsum(counts, 0) - counts
    b = batch[order]
    pos = torch.arange(n, device=x.device) - starts[b]
    L = int(counts.max())
    seq = h.new_zeros(B, L, h.size(-1))
    seq[b, pos] = h[order]
    mask = torch.zeros(B, L, dtype=torch.bool, device=x.device)
    mask[b, pos] = True
    return seq, mask, (order, b, pos), counts


def from_sequences(y, idx):
    """Inverse of to_sequences for per-position outputs y [B, L, ...] -> per-node rows."""
    order, b, pos = idx
    out = y.new_empty((order.numel(),) + tuple(y.shape[2:]))
    out[order] = y[b, pos]
    return out
