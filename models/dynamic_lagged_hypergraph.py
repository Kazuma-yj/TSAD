"""Normal-trained directed lagged hypergraph with an additive null control.

History encoders are variable-local; a target never sees its own history.
The null sums flexible functions of individual source histories. The joint
correction pools products of *distinct* source representations, using learned
state-dependent soft incidence and lag attention. Held-out temporal blocks
decide whether joint and individual edge increments have predictive support.
These finite-model predictive gains are not causal/conditional-MI proofs.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def historical_attributes(x, lags=(1, 2, 4, 8, 16, 32, 64), indices=None):
    """All four attributes at lag l end at t-l, including local means."""
    x = np.asarray(x, dtype=np.float32)
    ids = np.arange(len(x)) if indices is None else np.asarray(indices)
    cumulative = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0, dtype=np.float64)])
    blocks = []
    for lag in lags:
        if lag < 1:
            raise ValueError('Every lag must be strictly positive')
        right = np.maximum(ids - lag + 1, 1)
        last = x[right - 1]
        attrs = [last, last - x[np.maximum(right - 2, 0)]]
        for width in (4, 16):
            left = np.maximum(right - width, 0)
            attrs.append((cumulative[right] - cumulative[left]) / (right - left)[:, None])
        blocks.append(np.stack(attrs, -1))
    return np.stack(blocks, 2).astype(np.float32)


class AdditiveHistoryNull(nn.Module):
    """Generous additive control: two nonlinear layers plus linear skip/source."""
    def __init__(self, dims, attributes, hidden=64):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(dims, attributes, hidden) / np.sqrt(attributes))
        self.b1 = nn.Parameter(torch.zeros(dims, hidden))
        self.w2 = nn.Parameter(torch.randn(dims, hidden, hidden) / np.sqrt(hidden))
        self.b2 = nn.Parameter(torch.zeros(dims, hidden))
        self.readout = nn.Parameter(torch.randn(dims, dims, hidden) * .01 / np.sqrt(dims))
        self.linear = nn.Parameter(torch.zeros(dims, dims, attributes))
        self.bias = nn.Parameter(torch.zeros(dims))
        self.register_buffer('mask', 1 - torch.eye(dims))

    def forward(self, x):
        x = x.flatten(2)
        h = torch.tanh(torch.einsum('bca,cah->bch', x, self.w1) + self.b1)
        h = torch.tanh(torch.einsum('bch,chq->bcq', h, self.w2) + self.b2)
        return (torch.einsum('bch,jch->bj', h, self.readout * self.mask[..., None])
                + torch.einsum('bca,jca->bj', x, self.linear * self.mask[..., None]) + self.bias)


class DirectedLaggedNetwork(nn.Module):
    def __init__(self, dims, lags=7, hidden=16, edges=4, null_hidden=64):
        super().__init__()
        self.dims, self.hidden, self.edges = dims, hidden, edges
        self.null = AdditiveHistoryNull(dims, 4 * lags, null_hidden)
        self.encoder = nn.Parameter(torch.randn(dims, 4, hidden) / 2)
        self.encoder_bias = nn.Parameter(torch.randn(dims, hidden) * .05)
        self.lag_logits = nn.Parameter(torch.randn(edges, dims, lags) * .08)
        self.lag_query = nn.Parameter(torch.randn(edges, dims, hidden) * .03)
        self.incidence_logits = nn.Parameter(torch.randn(dims, edges, dims) * .35)
        self.incidence_query = nn.Parameter(torch.randn(dims, edges, hidden) * .05)
        self.readout = nn.Parameter(torch.randn(dims, edges, hidden) * .03)
        self.register_buffer('mask', (1 - torch.eye(dims))[:, None, :])
        self.register_buffer('node_center', torch.zeros(edges, dims, hidden))
        self.register_buffer('accepted', torch.ones(dims, edges))

    def structure(self, x, center=True):
        # This stage has no mixing between different variables.
        token = torch.tanh(torch.einsum('bcla,cah->bclh', x, self.encoder) + self.encoder_bias[:, None, :])
        lag_logits = self.lag_logits[None] + torch.einsum('bclh,ech->becl', token, self.lag_query)
        lag = torch.softmax(lag_logits, -1)
        node = torch.einsum('becl,bclh->bech', lag, token)
        if center:
            node = node - self.node_center
        logits = self.incidence_logits[None] + torch.einsum('bech,jeh->bjec', node, self.incidence_query)
        logits = logits.masked_fill(self.mask[None] == 0, -torch.inf)
        incidence = torch.softmax(logits, -1)
        return node, incidence, lag

    def forward(self, x, audited=True, details=False):
        base = self.null(x)
        node, w, lag = self.structure(x)
        first = torch.einsum('bjec,bech->bjeh', w, node)
        second = torch.einsum('bjec,bech->bjeh', w.square(), node.square())
        # sum_{i != k} w_i w_k h_i h_k: no single-source squared terms.
        denominator = (1 - w.square().sum(-1)).clamp_min(.05)
        interaction = (first.square() - second) / denominator[..., None]
        edge = (interaction * self.readout).sum(-1)
        prediction = base + (edge * self.accepted if audited else edge).sum(-1)
        if details:
            return prediction, base, edge, w, lag
        return prediction


def select_higher_order_slots(base, full, edge, ay, min_gain=.01):
    """Return a [target, slot] support mask from ordered normal predictions.

    base and full have shape [time, target]; edge has shape [time, target, slot].
    ay is the standardized observed target array on the normal audit segment.
    """
    error0, error1 = (base - ay)**2, (full - ay)**2
    blocks = np.array_split(np.arange(len(ay)), 8)
    block_gain = np.stack([(error0[b] - error1[b]).mean(0) for b in blocks])
    relative = (error0.mean(0) - error1.mean(0)) / np.maximum(error0.mean(0), 1e-8)
    lower = block_gain.mean(0) - 1.96 * block_gain.std(0, ddof=1) / np.sqrt(8)
    target_ok = (relative > min_gain) & (lower > 0) & ((block_gain > 0).sum(0) >= 6)
    ablated = ((full[..., None] - edge - ay[..., None])**2 - error1[..., None])
    edge_blocks = np.stack([ablated[b].mean(0) for b in blocks])
    edge_ok = (edge_blocks.mean(0) > 0) & ((edge_blocks > 0).sum(0) >= 5)
    accepted = target_ok[:, None] & edge_ok
    # Pruning can remove cancellation partners: recheck the actual pruned predictor.
    pruned = base + (edge * accepted).sum(-1)
    pruned_error = (pruned - ay)**2
    pg = np.stack([(error0[b] - pruned_error[b]).mean(0) for b in blocks])
    accepted &= ((pg.mean(0) > 0) & ((pg > 0).sum(0) >= 6))[:, None]
    return accepted

class DynamicLaggedHypergraph:
    """Lagged relation network with its saved normalization and weights."""
    def __init__(self, lags=(1, 2, 4, 8, 16, 32, 64), hidden=16, edges=4,
                 null_hidden=64, min_gain=.01):
        self.lags, self.hidden, self.edges, self.null_hidden = tuple(lags), hidden, edges, null_hidden
        self.min_gain = min_gain

    def build_network(self):
        return DirectedLaggedNetwork(len(self.center), len(self.lags), self.hidden, self.edges, self.null_hidden)

    def attributes(self, x, indices=None):
        z = np.clip((np.asarray(x) - self.center) / self.scale, -10, 10)
        return historical_attributes(z, self.lags, indices)

    def network(self, device='cpu'):
        if getattr(self, '_model', None) is None or str(next(self._model.parameters()).device) != str(device):
            self._model = self.build_network().to(device).eval()
            self._model.load_state_dict(self.state)
        return self._model

    def predict(self, x, device='cpu', batch_size=256, variant='audited'):
        model = self.network(device)
        out = []
        # Chunk feature construction avoids a T*C*L*A allocation on long SWaT.
        with torch.no_grad():
            for start in range(0, len(x), 8192):
                left = max(0, start - 128)
                a = self.attributes(x[left:min(len(x), start+8192)])[start-left:]
                for b in torch.as_tensor(a, device=device).split(batch_size):
                    if variant == 'null':
                        pred = model.null(b)
                    else:
                        pred = model(b, audited=variant == 'audited')
                    out.append(pred.cpu().numpy())
        return np.concatenate(out)

    def errors(self, x, device='cpu', variant='audited'):
        z = (np.asarray(x) - self.center) / self.scale
        errors = ((self.predict(x, device=device, variant=variant) - z)**2).astype(np.float32)
        if getattr(self, 'score_mode', 'all') == 'validated':
            keep = self.state['accepted'].numpy().any(1)
            if not keep.any():
                raise ValueError('No normal-validated hyperedges: no high-order anomaly readout is available')
            errors = errors[:, keep]
        return errors

    def describe_structure(self, x, device='cpu', samples=2048):
        ids = np.linspace(128, len(x)-1, min(samples, len(x)-128), dtype=int)
        a = torch.as_tensor(self.attributes(x, ids), device=device)
        weights, lag_weights = [], []
        with torch.no_grad():
            for b in a.split(256):
                _, w, lag = self.network(device).structure(b)
                weights.append(w.cpu().numpy()); lag_weights.append(lag.cpu().numpy())
        w, lag = np.concatenate(weights), np.concatenate(lag_weights)
        return dict(incidence_mean=w.mean(0), incidence_std=w.std(0), lag_mean=lag.mean(0),
                    lag_std=lag.std(0), effective_sources=np.exp(-(w*np.log(w.clip(1e-12))).sum(-1)).mean(0),
                    accepted=self.state['accepted'].numpy(), lags=np.array(self.lags))

    def __getstate__(self):
        state = dict(self.__dict__); state['_model'] = None
        return state
