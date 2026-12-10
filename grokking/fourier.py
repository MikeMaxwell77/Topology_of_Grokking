"""Fixed arithmetic-coordinate Fourier measurements; see research/TEMPORAL_FOURIER.md."""
from __future__ import annotations

import numpy as np
import torch


def transform(x, dimensions):
    x = torch.as_tensor(x, dtype=torch.float64)
    if not torch.isfinite(x).all() or any(x.shape[d] < 2 for d in range(dimensions)):
        raise ValueError('need finite signals and cyclic axes of length >= 2')
    return torch.fft.fftn(x, dim=tuple(range(dimensions)), norm='ortho')


def energy(coefficients, dimensions):
    power = coefficients.abs().square()
    return power.sum(tuple(range(dimensions, power.ndim))) if power.ndim > dimensions else power


def pair_bins(power):
    """Aggregate conjugate orbits, including self-conjugate Nyquist bins once."""
    shape = power.shape
    ids, masses = [], []
    for index in np.ndindex(*shape):
        partner = tuple((-k) % n for k, n in zip(index, shape))
        if index <= partner:
            ids.append(index)
            masses.append(float(power[index]) + (float(power[partner]) if partner != index else 0.))
    return ids, np.asarray(masses)


def distribution(mass, topk=(1, 3, 5)):
    mass = np.asarray(mass, dtype=float)
    total = mass.sum()
    if total <= 0:
        return dict(energy=0., entropy=None, normalized_entropy=None, effective_count=None,
                    participation=None, topk={str(k): None for k in topk})
    q = mass / total
    entropy = float(-(q[q > 0] * np.log(q[q > 0])).sum())
    return dict(energy=float(total), entropy=entropy,
                normalized_entropy=entropy / np.log(len(q)) if len(q) > 1 else 0.,
                effective_count=float(np.exp(entropy)), participation=float(1 / (q @ q)),
                topk={str(k): float(np.sort(q)[-k:].sum()) for k in topk})


def regions(shape):
    p = shape[0]
    axes = np.indices(shape)
    dc = np.all(axes == 0, axis=0)
    if len(shape) == 1:
        return {'dc': dc}
    a, b = axes[:2]
    if len(shape) == 3:
        return dict(dc=dc, task_line=(a == b) & ((a + axes[2]) % p == 0) & ~dc)
    return dict(dc=dc, a_only=(a != 0) & (b == 0), b_only=(a == 0) & (b != 0),
                sum=(a == b) & ~dc, difference=((a + b) % p == 0) & ~dc,
                mixed=(a != 0) & (b != 0),
                other_mixed=(a != 0) & (b != 0) & (a != b) & ((a+b) % p != 0))


def measure(coefficients, dimensions):
    power = energy(coefficients, dimensions).cpu().numpy()
    ids, masses = pair_bins(power)
    nonconstant = float(power.sum() - power.flat[0])
    masks = regions(power.shape)
    result = dict(all=distribution(masses), nonconstant=distribution(masses[1:]),
                  dc_energy=float(power.flat[0]), regions={},
                  dominant=[list(ids[i]) for i in np.argsort(-masses[1:], kind='stable')[:5] + 1])
    for name, mask in masks.items():
        value = float(power[mask].sum())
        result['regions'][name] = dict(energy=value, fraction=value / nonconstant
                                     if nonconstant > 0 and name != 'dc' else None)
    return result, power, ids, masses


def temporal(current, previous, dt, dimensions, previous_dt=None, previous_velocity=None):
    if dt <= 0:
        raise ValueError('checkpoint spacing must be positive')
    p, q = energy(current, dimensions), energy(previous, dimensions)
    delta = current - previous
    speed = float(torch.linalg.vector_norm(delta) / dt)
    norm = float(torch.linalg.vector_norm(previous))
    result = dict(spacing=dt, velocity=speed, normalized_velocity=speed/norm if norm else None,
                  speed_acceleration=(speed-previous_velocity)/((dt+previous_dt)/2)
                  if previous_velocity is not None else None)
    if float(p.sum()) > 0 and float(q.sum()) > 0:
        pp, qq = p/p.sum(), q/q.sum()
        midpoint = (pp+qq)/2
        def kl(x):
            valid = x > 0
            return (x[valid] * (x[valid]/midpoint[valid]).log()).sum()
        result.update(tv=float((pp-qq).abs().sum()/2), js=float((kl(pp)+kl(qq))/2))
    else:
        result.update(tv=None, js=None)
    growth = (p-q)/dt
    velocity = energy(delta, dimensions).sqrt()/dt
    # Weighted phase cosine across non-negligible feature coefficients.
    threshold = max(float(current.abs().max()), float(previous.abs().max())) * 1e-8
    valid = (current.abs() > threshold) & (previous.abs() > threshold)
    phase = torch.angle(current[valid] * previous[valid].conj())
    result.update(phase_valid_count=int(valid.sum()),
                  phase_mean_cosine=float(phase.cos().mean()) if phase.numel() else None)
    if current.ndim == dimensions + 1:
        # Principal-angle affinity between the real sin/cos feature spans.
        affinities = []
        for x,y in zip(current.reshape(-1,current.shape[-1]),previous.reshape(-1,previous.shape[-1])):
            if float(x.norm()) <= threshold or float(y.norm()) <= threshold:
                affinities.append(np.nan)
                continue
            bases=[]
            for z in (x,y):
                u,s,_=torch.linalg.svd(torch.stack((z.real,z.imag),dim=1),full_matrices=False)
                bases.append(u[:,s > s.max()*1e-8])
            u,v=bases
            affinities.append(float((u.T@v).square().sum()/max(u.shape[1],v.shape[1])))
        finite=[v for v in affinities if np.isfinite(v)]
        result['mean_frequency_subspace_affinity']=float(np.mean(finite)) if finite else None
    return result, growth.cpu().numpy(), velocity.cpu().numpy()


def reconstruct(coefficients, mask, dimensions):
    mask = torch.as_tensor(mask, device=coefficients.device)
    shape = mask.shape
    partner = mask
    for axis, n in enumerate(shape):
        partner = partner.index_select(axis, (-torch.arange(n, device=mask.device)) % n)
    if not torch.equal(mask, partner):
        raise ValueError('reconstruction must retain complete conjugate pairs')
    expanded = mask.reshape(*shape, *([1] * (coefficients.ndim-dimensions)))
    return torch.fft.ifftn(coefficients * expanded, dim=tuple(range(dimensions)), norm='ortho').real
