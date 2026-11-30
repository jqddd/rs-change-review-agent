"""Inference-only, real-valued grouped selective scan in pure PyTorch.

The recurrence is the same as state-spaces/mamba selective_scan_ref:
    x[t] = exp(delta[t] * A) * x[t-1] + delta[t] * B[t] * u[t]
    y[t] = sum(C[t] * x[t]) + D * u[t]
Chunked affine prefix composition avoids division by exp(cumsum(...)), which
can underflow over long sequences. This is a computational backend port, not
a substitute model. Tests compare it with the retained official reference.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def selective_scan_torch(u, delta, A, B, C, D=None, delta_bias=None,
                         delta_softplus=True, chunk_size=256):
    if A.is_complex() or B.ndim != 4 or C.ndim != 4:
        raise ValueError("This inference port supports real A and grouped B/C shaped (batch,groups,state,length)")
    if chunk_size < 1 or u.ndim != 3 or delta.shape != u.shape:
        raise ValueError("Invalid chunk size or scan input shapes")
    batch, dim, length = u.shape
    groups, states = B.shape[1:3]
    if dim % groups or A.shape != (dim, states) or C.shape != B.shape:
        raise ValueError("Incompatible grouped selective-scan shapes")
    source_dtype = u.dtype
    u, delta, A, B, C = [x.float() for x in (u, delta, A, B, C)]
    if delta_bias is not None:
        delta = delta + delta_bias.float().view(1, dim, 1)
    if delta_softplus:
        delta = F.softplus(delta)
    state = u.new_zeros(batch, dim, states)
    result = torch.empty_like(u)
    for start in range(0, length, chunk_size):
        stop = min(length, start + chunk_size)
        dt = delta[:, :, start:stop]
        bc = B[:, :, :, start:stop].repeat_interleave(dim // groups, dim=1)
        cc = C[:, :, :, start:stop].repeat_interleave(dim // groups, dim=1)
        factors = torch.exp(dt.unsqueeze(2) * A.view(1, dim, states, 1))
        # Match the reference einsum's dt * B * u ordering.
        offsets = dt.unsqueeze(2) * bc * u[:, :, start:stop].unsqueeze(2)
        offset = 1
        while offset < stop - start:
            next_factors = factors.clone()
            next_offsets = offsets.clone()
            next_offsets[..., offset:] = offsets[..., offset:] + factors[..., offset:] * offsets[..., :-offset]
            next_factors[..., offset:] = factors[..., offset:] * factors[..., :-offset]
            factors, offsets = next_factors, next_offsets
            offset *= 2
        state_sequence = offsets + factors * state.unsqueeze(-1)
        result[:, :, start:stop] = (state_sequence * cc).sum(dim=2)
        state = state_sequence[..., -1]
    if D is not None:
        result = result + u * D.float().view(1, dim, 1)
    return result.to(source_dtype)


class TorchSelectiveScan:
    @staticmethod
    def apply(u, delta, A, B, C, D=None, delta_bias=None,
              delta_softplus=False, nrows=1, backnrows=1, oflex=True):
        if torch.is_grad_enabled() and any(x.requires_grad for x in (u, delta, A, B, C)):
            raise RuntimeError("Portable MambaSCD scan is exposed for inference only")
        return selective_scan_torch(u, delta, A, B, C, D, delta_bias, delta_softplus)
