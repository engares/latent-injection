"""Training-free interventions with a measured relative L2 perturbation budget."""
import math
import torch
import torch.nn.functional as F

OPERATORS = ("add", "angular", "multiply", "replace")


def intervene(hidden, direction, strength, operator):
    if operator not in OPERATORS:
        raise ValueError("Unknown intervention operator: " + operator)
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Matched perturbation strength must be in [0, 1].")
    if strength == 0:
        return hidden
    norm = hidden.norm(dim=-1, keepdim=True)
    unit = F.normalize(hidden, dim=-1)
    target = F.normalize(direction, dim=-1)
    if operator == "angular":
        # A spherical step with chord length strength * ||hidden||.
        tangent = target - (target * unit).sum(dim=-1, keepdim=True) * unit
        valid = tangent.norm(dim=-1, keepdim=True) > 1e-7
        tangent = F.normalize(tangent, dim=-1)
        cosine = 1 - strength ** 2 / 2
        rotated = norm * (cosine * unit + math.sqrt(1 - cosine ** 2) * tangent)
        return torch.where(valid, rotated, hidden)
    if operator == "add":
        delta = target
    elif operator == "multiply":
        centered = direction - direction.mean(dim=-1, keepdim=True)
        scale = centered.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        delta = hidden * torch.tanh(centered / scale)
    else:
        # Move toward a norm-matched replacement, without overshooting it.
        delta = norm * target - hidden
        fraction = (strength * norm / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1)
        return hidden + fraction * delta
    return hidden + strength * norm * F.normalize(delta, dim=-1)
