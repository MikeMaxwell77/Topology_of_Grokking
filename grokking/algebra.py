"""Observational geometry and unconstrained linear group probes (row vectors).

No function in this module changes a network or consumes a global RNG.
Undefined statistics are None, rather than evidence of perfect structure.
"""
from __future__ import annotations

import numpy as np


def cloud(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('expected a nonempty finite matrix')
    return x


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 and np.isfinite(numerator) else None


def error(prediction, target):
    """Squared Frobenius residual / target energy; zero energy is undefined."""
    prediction, target = cloud(prediction), cloud(target)
    if prediction.shape != target.shape:
        raise ValueError('prediction and target shapes differ')
    return ratio(np.square(prediction - target).sum(), np.square(target).sum())


def effective_rank(x):
    """Entropy effective rank of squared singular values; zero matrix has rank 0."""
    s = np.linalg.svd(cloud(x), compute_uv=False)
    mass = s * s
    if not mass.sum():
        return 0.
    weights = mass[mass > 0] / mass.sum()
    return float(np.exp(-np.sum(weights * np.log(weights))))


def silhouette(x, labels, *, max_samples=256, seed=0):
    """Euclidean silhouette of a fixed subsample; singleton contribution is 0.

    Distances use O(m*d) scratch, not an n*n domain distance matrix.
    """
    x = cloud(x)
    labels = np.asarray(labels)
    if max_samples < 2:
        raise ValueError('silhouette sample cap must be >= 2')
    ids = np.random.default_rng(seed).choice(len(x), min(len(x), max_samples), replace=False)
    x, labels = x[ids], labels[ids]
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    if len(groups) < 2 or len(groups) == len(x):
        return None
    values = []
    for i, point in enumerate(x):
        own = np.flatnonzero(labels == labels[i])
        if len(own) == 1:
            values.append(0.)
            continue
        distances = np.linalg.norm(x - point, axis=1)
        a = distances[own].sum() / (len(own) - 1)
        b = min(distances[g].mean() for g in groups if labels[g[0]] != labels[i])
        values.append(float((b - a) / max(a, b)) if max(a, b) else 0.)
    return float(np.mean(values))


def equivalence(x, labels, *, permutations=0, seed=0, silhouette_samples=256):
    """Exact pair-weighted distances, population variances, centroid geometry."""
    x = cloud(x)
    labels = np.asarray(labels)
    if labels.shape != (len(x),) or permutations < 0:
        raise ValueError('one label per input and nonnegative permutations required')
    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    sums = np.zeros((len(classes), x.shape[1]))
    np.add.at(sums, inverse, x)
    centroids = sums / counts[:, None]
    scatter = float(np.square(x - centroids[inverse]).sum())
    # For a class of n points: sum over ordered distinct pairs = 2*n*SSE.
    class_scatter = np.bincount(inverse, weights=np.square(x - centroids[inverse]).sum(1))
    within_sum = float(2 * (counts * class_scatter).sum())
    within_pairs = int((counts * (counts - 1)).sum())
    total_sum = float(2 * len(x) * np.square(x - x.mean(0)).sum())
    between_pairs = len(x) * (len(x) - 1) - within_pairs
    dw = ratio(within_sum, within_pairs)
    db = ratio(max(0., total_sum - within_sum), between_pairs)
    q = 1 - dw / db if dw is not None and db is not None and db > 0 else None
    norms = np.square(centroids).sum(1)
    distances = np.sqrt(np.maximum(0., norms[:, None] + norms[None, :] - 2 * centroids @ centroids.T))
    np.fill_diagonal(distances, 0.)
    result = dict(q=q, within_distance=dw, between_distance=db,
                  within_ordered_pairs=within_pairs, between_ordered_pairs=between_pairs,
                  within_variance=scatter / len(x),
                  between_variance=float((counts[:, None] * np.square(centroids - x.mean(0))).sum() / len(x)),
                  centroid_classes=classes.tolist(), centroid_distances=distances.tolist(),
                  centroid_effective_rank=effective_rank(centroids - centroids.mean(0)),
                  silhouette=silhouette(x, labels, max_samples=silhouette_samples, seed=seed))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        # Only Q is needed; avoid repeating SVD/silhouette for every permutation.
        shuffled = rng.permutation(inverse)
        null_sums = np.zeros_like(sums)
        np.add.at(null_sums, shuffled, x)
        ss = np.bincount(shuffled, weights=np.square(x - null_sums[shuffled] / counts[shuffled, None]).sum(1))
        ws = float(2 * (counts * ss).sum())
        w, b = ratio(ws, within_pairs), ratio(max(0., total_sum - ws), between_pairs)
        null.append(1 - w / b if w is not None and b is not None and b > 0 else None)
    valid = [v for v in null if v is not None]
    result['null_q'] = null
    result['null_q_upper_p'] = ((1 + sum(v >= q for v in valid)) / (1 + len(valid))
                               if q is not None and valid else None)
    return result


def fit_translation(x, y, *, ridge=1e-3):
    """X A ~= Y. Minimize ||XA-Y||²/n + ridge*||A||², with no intercept."""
    x, y = cloud(x), cloud(y)
    if x.shape != y.shape or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('matching matrices and positive fixed ridge required')
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    return (vh.T * (s / (s * s + len(x) * ridge))) @ (u.T @ y)


def spectrum(a, fitting_x, modulus):
    """Restrict A to the input span supported by fitting samples only."""
    x = cloud(fitting_x)
    _, s, vh = np.linalg.svd(x, full_matrices=False)
    tolerance = s[0] * max(x.shape) * np.finfo(float).eps if s[0] else 0.
    basis = vh[s > tolerance].T
    if not basis.shape[1]:
        return dict(supported_rank=0, eigenvalues=[], magnitudes=[], phases=[], root_distances=[],
                    singular_values=[], conditioning=None, effective_rank=0., complexity=0., span_leakage=None)
    restricted = basis.T @ a @ basis
    eig = np.linalg.eigvals(restricted)
    roots = np.exp(2j * np.pi * np.arange(modulus) / modulus)
    singular = np.linalg.svd(restricted, compute_uv=False)
    return dict(supported_rank=basis.shape[1], eigenvalues=np.column_stack((eig.real, eig.imag)).tolist(),
                magnitudes=np.abs(eig).tolist(), phases=np.angle(eig).tolist(),
                root_distances=np.abs(eig[:, None] - roots).min(1).tolist(),
                singular_values=singular.tolist(), conditioning=ratio(singular[0], singular[-1]),
                effective_rank=effective_rank(restricted), complexity=float(np.square(a).sum()),
                span_leakage=error(x @ a @ basis @ basis.T, x @ a))


def translation_indices(modulus, da=0, db=0):
    a, b = np.indices((modulus, modulus))
    return (((a + da) % modulus) * modulus + (b + db) % modulus).ravel()


def probe_split(modulus, train_indices, *, seed=0, orbit_fraction=.2, targets=None):
    """Reserve whole rows/columns BEFORE fitting. Fit edges have two train endpoints.

    Both maps share the same excluded rows/columns, preventing cross-map leakage.
    Orbit evaluation includes the entire reserved column (a) or row (b).
    """
    if modulus < 3 or not 0 < orbit_fraction < .5:
        raise ValueError('need modulus >= 3 and orbit fraction in (0,.5)')
    rng = np.random.default_rng(seed)
    count = max(1, int(modulus * orbit_fraction))
    rows = rng.permutation(modulus)[:count]
    columns = rng.permutation(modulus)[:count]
    a, b = np.indices((modulus, modulus)).reshape(2, -1)
    reserved = np.isin(a, rows) | np.isin(b, columns)
    training = np.zeros(modulus * modulus, dtype=bool)
    training[np.asarray(train_indices, dtype=int)] = True
    splits = {}
    for axis, da, db, orbit in [('a', 1, 0, np.isin(b, columns)), ('b', 0, 1, np.isin(a, rows))]:
        target = translation_indices(modulus, da, db) if targets is None else targets[axis]
        fit = training & training[target] & ~reserved & ~reserved[target]
        # Interior evaluation endpoints never occur in either map's fit support.
        heldout = ~training & ~training[target] & ~reserved & ~reserved[target]
        splits[axis] = dict(fit=np.flatnonzero(fit), heldout=np.flatnonzero(heldout),
                            orbit=np.flatnonzero(orbit), target=target)
    return splits


def group_probe(x, modulus, splits, *, ridge=1e-3, composition=(2, 3), orders=None,
                invariance_target=None):
    x = cloud(x)
    if len(x) != modulus ** 2:
        raise ValueError('group probe requires lexicographically ordered complete domain')
    if any(not isinstance(k, (int, np.integer)) or k < 1 for k in composition):
        raise ValueError('composition powers must be positive integers')
    maps, results = {}, {}
    for axis in ('a', 'b'):
        split = splits[axis]
        fit, target = split['fit'], split['target']
        item = dict(fit_count=len(fit), heldout_count=len(split['heldout']), orbit_count=len(split['orbit']))
        results[axis] = item
        if not len(fit):
            item.update(status='unavailable: no fitting edges', evaluations={})
            continue
        transform = fit_translation(x[fit], x[target[fit]], ridge=ridge)
        maps[axis] = transform
        order = modulus if orders is None else orders[axis]
        item.update(status='ok', order=order, spectrum=spectrum(transform, x[fit], order), evaluations={})
        for name in ('fit', 'heldout', 'orbit'):
            ids = split[name]
            if not len(ids):
                item['evaluations'][name] = None
                continue
            with np.errstate(over='ignore', invalid='ignore'):
                closure = x[ids] @ np.linalg.matrix_power(transform, order)
            values = dict(translation=error(x[ids] @ transform, x[target[ids]]),
                          closure=error(closure, x[ids]) if np.isfinite(closure).all() else None,
                          closure_finite=bool(np.isfinite(closure).all()), composition={})
            for k in sorted(set(composition)):
                shift = np.arange(len(x))
                for _ in range(k):
                    shift = target[shift]
                predicted = x[ids] @ np.linalg.matrix_power(transform, k)
                values['composition'][str(k)] = error(predicted, x[shift[ids]]) if np.isfinite(predicted).all() else None
            item['evaluations'][name] = values
    # Intersection of heldout source sets: maps were fitted without these inputs.
    ids = np.intersect1d(splits['a']['heldout'], splits['b']['heldout'])
    results['joint_heldout_count'] = len(ids)
    if len(ids) and len(maps) == 2:
        a, b = maps['a'], maps['b']
        results['commutativity'] = error(x[ids] @ a @ b, x[ids] @ b @ a)
        results['operand_similarity'] = error(x[ids] @ a, x[ids] @ b)
        shift = translation_indices(modulus, 1, -1) if invariance_target is None else invariance_target
        results['target_preserving_invariance'] = error(x[shift[ids]], x[ids])
    else:
        results.update(commutativity=None, operand_similarity=None, target_preserving_invariance=None)
    return results, maps


def intertwining(x, weight, source_map, target_map):
    """Actual linear operation, evaluated on observed source rows X.

    Weight uses torch convention (output,input); row maps use (input,input).
    Bias must be handled separately; the study network has no linear biases.
    """
    x = cloud(x)
    w = np.asarray(weight, dtype=float).T
    return error(x @ source_map @ w, x @ w @ target_map)


def activation_controls(x, *, seed=0):
    x = cloud(x)
    rng = np.random.default_rng(seed)
    centered = x - x.mean(0)
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    # Random left singular vectors, exact sample covariance and effective rank.
    z = rng.normal(size=(len(x), len(s)))
    z -= z.mean(0)
    q, _ = np.linalg.qr(z, mode='reduced')
    matched = (q * s) @ vh + x.mean(0)
    return dict(random=rng.normal(size=x.shape), covariance_matched=matched,
                shuffled_assignment=x[rng.permutation(len(x))])
