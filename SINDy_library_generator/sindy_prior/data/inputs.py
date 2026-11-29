"""Input signals u(t) (DESIGN §2.5).

One of {multisine, low-pass filtered noise, random steps}, chosen uniformly per
trajectory. Frequencies and hold times are set relative to the system's
characteristic rate ``r`` (§2.6). Amplitude ``A ~ exp(U[log 0.1, log 5])``.
"""
from __future__ import annotations

import math

import torch

# Ranges relative to the characteristic rate r (see NOTES.md).
FREQ_REL = (0.1, 3.0)  # angular frequency / r for multisine and noise cutoff
HOLD_REL = (0.5, 10.0)  # mean hold time * r for random steps
N_SINES = (3, 8)


def _loguniform(lo: float, hi: float, shape, gen, device, dtype) -> torch.Tensor:
    return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(shape, generator=gen, device=device, dtype=dtype))


def multisine(t: torch.Tensor, r: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Sum of 3-8 sines with random frequencies and phases, unit RMS.

    t: ``[B, G]`` times, r: ``[B]`` rates -> ``[B, G]``.
    """
    B, dev, dt = t.shape[0], t.device, t.dtype
    kmax = N_SINES[1]
    k = torch.randint(N_SINES[0], kmax + 1, (B, 1), generator=gen, device=dev)
    w = r.view(B, 1) * _loguniform(*FREQ_REL, (B, kmax), gen, dev, dt)  # [B, kmax]
    ph = 2 * math.pi * torch.rand(B, kmax, generator=gen, device=dev, dtype=dt)
    active = (torch.arange(kmax, device=dev).view(1, -1) < k).to(dt)  # [B, kmax]
    s = (torch.sin(w.unsqueeze(1) * t.unsqueeze(-1) + ph.unsqueeze(1)) * active.unsqueeze(1)).sum(-1)
    return s / torch.sqrt(k.to(dt) / 2)


def lowpass_noise(t: torch.Tensor, r: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Gaussian noise through a 2nd-order low-pass magnitude response, unit std.

    t: ``[B, G]`` uniform grid per row, r: ``[B]`` -> ``[B, G]``.
    """
    B, G, dev, dt = t.shape[0], t.shape[1], t.device, t.dtype
    step = (t[:, 1] - t[:, 0]).view(B, 1)
    wc = r.view(B, 1) * _loguniform(*FREQ_REL, (B, 1), gen, dev, dt)
    noise = torch.randn(B, G, generator=gen, device=dev, dtype=dt)
    spec = torch.fft.rfft(noise, dim=-1)
    freqs = torch.fft.rfftfreq(G, device=dev).to(dt).view(1, -1) / step  # cycles per time unit
    H = 1.0 / torch.sqrt(1.0 + (2 * math.pi * freqs / wc) ** 4)
    s = torch.fft.irfft(spec * H, n=G, dim=-1)
    s = s - s.mean(-1, keepdim=True)
    return s / s.std(-1, keepdim=True).clamp_min(1e-12)


def random_steps(t: torch.Tensor, r: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Piecewise-constant levels U[-sqrt3, sqrt3] with exponential hold times.

    t: ``[B, G]``, r: ``[B]`` -> ``[B, G]``.
    """
    B, dev, dt = t.shape[0], t.device, t.dtype
    mean_hold = _loguniform(*HOLD_REL, (B, 1), gen, dev, dt) / r.view(B, 1)
    duration = (t[:, -1] - t[:, 0]).view(B, 1)
    H = int(torch.ceil((duration / mean_hold).max() * 3).item()) + 8
    holds = -torch.log(torch.rand(B, H, generator=gen, device=dev, dtype=dt).clamp_min(1e-12)) * mean_hold
    switch = t[:, :1] + torch.cumsum(holds, dim=-1)  # [B, H]
    levels = (2 * torch.rand(B, H + 1, generator=gen, device=dev, dtype=dt) - 1) * math.sqrt(3.0)
    idx = torch.searchsorted(switch.contiguous(), t.contiguous(), right=True).clamp_max(H)
    return torch.gather(levels, 1, idx)


SIGNALS = (multisine, lowpass_noise, random_steps)


def sample_inputs(
    t: torch.Tensor,
    r: torch.Tensor,
    gen: torch.Generator,
    amp_range: tuple[float, float] = (0.1, 5.0),
) -> torch.Tensor:
    """Sample one input channel per trajectory.

    Args:
        t: ``[B, G]`` uniform time grid per trajectory.
        r: ``[B]`` characteristic rates.
    Returns:
        ``u: [B, G, 1]``.
    """
    B, dev, dt = t.shape[0], t.device, t.dtype
    kind = torch.randint(0, len(SIGNALS), (B,), generator=gen, device=dev)
    out = torch.zeros_like(t)
    for i, fn in enumerate(SIGNALS):
        sel = kind == i
        if sel.any():
            out[sel] = fn(t[sel], r[sel], gen)
    A = _loguniform(*amp_range, (B, 1), gen, dev, dt)
    return (A * out).unsqueeze(-1)
