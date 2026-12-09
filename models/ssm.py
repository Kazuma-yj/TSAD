"""Pure-PyTorch selective scans for the MSTFAD state-space encoder.

For input ``x`` and data-dependent ``delta``, ``b`` and ``c``, both public
implementations evaluate the discretized recurrence from SPEC section 4.2:

``state_t = exp(delta_t * A) * state_(t-1) + delta_t * b_t * x_t``
``y_t     = sum_n(c_t * state_t)``

``selective_scan_ref`` is deliberately serial and serves as the correctness
oracle. ``selective_scan_chunked`` scans affine recurrences in parallel inside
bounded chunks and passes only the last state between chunks. Neither function
depends on mamba-ssm or causal-conv1d.

Mixed-precision callers must enter these functions with autocast disabled and
float32 tensors, as required by SPEC section 2.2. The functions themselves do
not force a dtype so CPU float64 gradcheck remains possible.
"""

from __future__ import annotations

from typing import Literal, overload

import torch
from torch import Tensor


def _validate_inputs(
    x: Tensor,
    delta: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    initial_state: Tensor | None,
) -> tuple[int, int, int, int]:
    if x.ndim != 3:
        raise ValueError(f"x must have shape (B, L, D), got {tuple(x.shape)}")
    batch, length, d_inner = x.shape
    if length == 0:
        raise ValueError("selective scan requires a non-empty sequence")
    if delta.shape != x.shape:
        raise ValueError(
            f"delta must match x shape {tuple(x.shape)}, got {tuple(delta.shape)}"
        )
    if a.ndim != 2 or a.shape[0] != d_inner:
        raise ValueError(
            f"a must have shape ({d_inner}, N), got {tuple(a.shape)}"
        )
    d_state = a.shape[1]
    expected_bc = (batch, length, d_state)
    if b.shape != expected_bc:
        raise ValueError(f"b must have shape {expected_bc}, got {tuple(b.shape)}")
    if c.shape != expected_bc:
        raise ValueError(f"c must have shape {expected_bc}, got {tuple(c.shape)}")
    if initial_state is not None and initial_state.shape != (
        batch,
        d_inner,
        d_state,
    ):
        raise ValueError(
            "initial_state must have shape "
            f"({batch}, {d_inner}, {d_state}), got {tuple(initial_state.shape)}"
        )

    tensors = (x, delta, a, b, c)
    if not all(tensor.is_floating_point() for tensor in tensors):
        raise TypeError("selective scan inputs must all be floating-point tensors")
    if any(tensor.dtype != x.dtype for tensor in tensors[1:]):
        raise TypeError("selective scan inputs must all use the same dtype")
    if any(tensor.device != x.device for tensor in tensors[1:]):
        raise ValueError("selective scan inputs must all be on the same device")
    if initial_state is not None:
        if not initial_state.is_floating_point():
            raise TypeError("initial_state must be floating point")
        if initial_state.dtype != x.dtype or initial_state.device != x.device:
            raise TypeError("initial_state must match x dtype and device")
    return batch, length, d_inner, d_state


def _start_state(
    x: Tensor,
    batch: int,
    d_inner: int,
    d_state: int,
    initial_state: Tensor | None,
) -> Tensor:
    if initial_state is not None:
        return initial_state
    return x.new_zeros(batch, d_inner, d_state)


@overload
def selective_scan_ref(
    x: Tensor,
    delta: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    initial_state: Tensor | None = None,
    return_last_state: Literal[False] = False,
) -> Tensor: ...


@overload
def selective_scan_ref(
    x: Tensor,
    delta: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    initial_state: Tensor | None = None,
    return_last_state: Literal[True] = True,
) -> tuple[Tensor, Tensor]: ...


def selective_scan_ref(
    x: Tensor,
    delta: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    initial_state: Tensor | None = None,
    return_last_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Reference selective scan using an explicit, unoptimized time loop."""

    batch, length, d_inner, d_state = _validate_inputs(
        x, delta, a, b, c, initial_state
    )
    state = _start_state(x, batch, d_inner, d_state, initial_state)
    outputs: list[Tensor] = []

    for time_index in range(length):
        delta_t = delta[:, time_index, :, None]
        transition_t = torch.exp(delta_t * a[None, :, :])
        input_t = (
            delta_t
            * b[:, time_index, None, :]
            * x[:, time_index, :, None]
        )
        state = transition_t * state + input_t
        output_t = (state * c[:, time_index, None, :]).sum(dim=-1)
        outputs.append(output_t)

    output = torch.stack(outputs, dim=1)
    if return_last_state:
        return output, state
    return output


def _affine_prefix_scan(
    transition: Tensor,
    input_term: Tensor,
) -> tuple[Tensor, Tensor]:
    """Inclusive parallel prefix scan of ``h <- transition*h + input``.

    Each pair ``(a, u)`` represents an affine map ``h -> a*h + u``.
    Composition is associative:

    ``(a2, u2) after (a1, u1) = (a2*a1, a2*u1 + u2)``.

    Iterative doubling therefore computes every within-chunk prefix in
    ``ceil(log2(chunk_length))`` tensor stages. Products only involve the
    stable discretized transitions; unlike a ratio-of-prefix-products formula,
    no inverse exponential can overflow.
    """

    prefix_transition = transition
    prefix_input = input_term
    offset = 1
    chunk_length = transition.shape[1]

    while offset < chunk_length:
        current_transition = prefix_transition[:, offset:]
        previous_transition = prefix_transition[:, :-offset]
        current_input = prefix_input[:, offset:]
        previous_input = prefix_input[:, :-offset]

        combined_transition = current_transition * previous_transition
        combined_input = current_transition * previous_input + current_input
        prefix_transition = torch.cat(
            (prefix_transition[:, :offset], combined_transition), dim=1
        )
        prefix_input = torch.cat((prefix_input[:, :offset], combined_input), dim=1)
        offset *= 2

    return prefix_transition, prefix_input


@overload
def selective_scan_chunked(
    x: Tensor,
    delta: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    chunk_size: int = 20,
    initial_state: Tensor | None = None,
    return_last_state: Literal[False] = False,
) -> Tensor: ...


@overload
def selective_scan_chunked(
    x: Tensor,
    delta: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    chunk_size: int = 20,
    initial_state: Tensor | None = None,
    return_last_state: Literal[True] = True,
) -> tuple[Tensor, Tensor]: ...


def selective_scan_chunked(
    x: Tensor,
    delta: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    chunk_size: int = 20,
    initial_state: Tensor | None = None,
    return_last_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Memory-bounded selective scan with parallel within-chunk prefixes."""

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    batch, length, d_inner, d_state = _validate_inputs(
        x, delta, a, b, c, initial_state
    )
    state = _start_state(x, batch, d_inner, d_state, initial_state)
    outputs: list[Tensor] = []

    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        delta_chunk = delta[:, start:stop, :, None]
        transition = torch.exp(delta_chunk * a[None, None, :, :])
        input_term = (
            delta_chunk
            * b[:, start:stop, None, :]
            * x[:, start:stop, :, None]
        )

        prefix_transition, prefix_input = _affine_prefix_scan(
            transition, input_term
        )
        states = prefix_transition * state[:, None, :, :] + prefix_input
        output_chunk = (states * c[:, start:stop, None, :]).sum(dim=-1)
        outputs.append(output_chunk)
        state = states[:, -1]

    output = torch.cat(outputs, dim=1)
    if return_last_state:
        return output, state
    return output
