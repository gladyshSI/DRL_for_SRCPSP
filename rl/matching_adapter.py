"""Progress-constrained decoding using the existing COAML assignment oracle."""

import torch

from engines.link_value_train_coaml import assignment_oracle


@torch.no_grad()
def solve_progress_matching(
    src: torch.Tensor, dst: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """Return a maximum-score nonempty matching in the input edge order.

    Inputs are one-dimensional tensors describing a complete machine × job
    graph. Scores must be finite floating-point values; node IDs are integers.
    Individual machines may stay idle. The result has theta's dtype and device
    and carries no gradients. Inputs are not modified.

    The legacy oracle uses zero-cost dummy assignments. If it selects no real
    edges, all real scores are nonpositive, so the best singleton is optimal
    among nonempty matchings. Use the supplied scores for this fallback,
    including any perturbation already applied by the caller. Singleton ties
    are resolved by the first position in the input edge order.

    Raises ValueError for invalid shapes, empty inputs, nonfinite scores,
    duplicate pairs, or an incomplete graph; TypeError for invalid dtypes.
    """
    if any(t.ndim != 1 for t in (src, dst, theta)):
        raise ValueError("src, dst, and theta must be one-dimensional")
    if src.shape != dst.shape or src.shape != theta.shape:
        raise ValueError("src, dst, and theta must have the same shape")
    if theta.numel() == 0:
        raise ValueError("Progress matching requires at least one candidate edge")
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if src.dtype not in integer_dtypes or dst.dtype not in integer_dtypes:
        raise TypeError("src and dst must contain integer node IDs")
    if theta.dtype not in (torch.float16, torch.float32, torch.float64):
        raise TypeError("theta must have dtype float16, float32, or float64")
    if not torch.isfinite(theta).all().item():
        raise ValueError("theta must contain only finite scores")

    sources = src.detach().cpu().tolist()
    destinations = dst.detach().cpu().tolist()
    pairs = list(zip(sources, destinations))
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate machine-job pairs are not allowed")
    if len(pairs) != len(set(sources)) * len(set(destinations)):
        raise ValueError("Expected a complete machine × candidate bipartite graph")

    action = assignment_oracle(src, dst, theta)
    if not action.any().item():
        action[theta.argmax()] = 1.0
    return action
