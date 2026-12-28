"""DivPrune Algorithm1-inspired deterministic cosine max-min reference.

This is a grouped Qwen diagnostic adaptation, not a new pruning method or
an exact global solution of the NP-hard diversity optimization problem.
"""
import torch


def select(features, k=96):
    if (not isinstance(features, torch.Tensor) or features.device.type != 'cpu'
            or features.ndim != 2 or not features.is_floating_point()
            or not bool(torch.isfinite(features).all()) or type(k) is not int
            or k < 1 or k > features.shape[0]):
        raise ValueError('Finite CPU feature matrix and legal fixed budget required')
    values = features.detach().double()
    norms = values.norm(dim=1, keepdim=True)
    if bool((norms == 0).any()):
        raise ValueError('Zero-norm features have undefined cosine distance')
    values = values / norms
    distances = (1 - values @ values.T).clamp(0, 2)
    distances.fill_diagonal_(torch.inf)
    # First token has the greatest distance to its nearest other token.
    chosen = [int(distances.min(dim=1).values.argmax())]
    if k > 1:
        distances.fill_diagonal_(0)
        nearest = distances[:, chosen[0]].clone()
        nearest[chosen] = -torch.inf
        while len(chosen) < k:
            current = int(nearest.argmax())
            chosen.append(current)
            nearest = torch.minimum(nearest, distances[:, current])
            nearest[chosen] = -torch.inf
    return sorted(chosen)


def coverage(features, ids):
    """Feature-space descriptor only; not a task-accuracy metric."""
    values = features.detach().double()
    norms = values.norm(dim=1, keepdim=True)
    if not bool(torch.isfinite(values).all()) or bool((norms == 0).any()):
        raise ValueError('Finite nonzero features')
    values = values / norms
    distances = (1 - values @ values[ids].T).clamp(0, 2)
    nearest = distances.min(dim=1).values
    return dict(mean_nearest_cosine_distance=float(nearest.mean()),
                max_nearest_cosine_distance=float(nearest.max()))
