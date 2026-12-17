"""Teacher-forced NLL/perplexity helpers for decoder quality studies.

The evaluator consumes one logits tensor at a time and records only the target
token log-probability.  It is intentionally separate from block admission and
performance timing: numerical gates remain unchanged and no full-vocabulary
logit archive is produced.
"""

from dataclasses import dataclass, field
import math
from typing import Iterable

import torch


@dataclass
class NLLAccumulator:
    """Streaming token NLL accumulator."""

    nll_sum: float = 0.0
    token_count: int = 0
    record_token_nll: bool = False
    token_nlls: list[float] = field(default_factory=list)

    def update(self, logits: torch.Tensor, target: torch.Tensor | int) -> float:
        """Add targets for one step and return the mean NLL for that step."""
        values = logits.float()
        if values.ndim == 1:
            values = values.unsqueeze(0)
        elif values.ndim > 2:
            values = values.reshape(-1, values.shape[-1])
        targets = torch.as_tensor(target, dtype=torch.long, device=values.device).reshape(-1)
        if values.shape[0] != targets.numel():
            raise ValueError(f"Batch mismatch: logits={tuple(values.shape)}, targets={tuple(targets.shape)}")
        if torch.any(targets < 0) or torch.any(targets >= values.shape[-1]):
            raise ValueError("Target token is outside the logits vocabulary")
        # Only this step's scalar target log-probabilities survive the update.
        target_nll = -torch.log_softmax(values, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
        scalars = target_nll.detach().cpu().tolist()
        self.nll_sum += float(sum(scalars))
        self.token_count += len(scalars)
        if self.record_token_nll:
            self.token_nlls.extend(float(value) for value in scalars)
        return float(target_nll.mean().item())

    def result(self) -> dict:
        if not self.token_count:
            raise ValueError("Cannot report NLL for an empty sequence")
        mean_nll = self.nll_sum / self.token_count
        result = dict(nll_sum=self.nll_sum, token_count=self.token_count, average_nll=mean_nll, perplexity=math.exp(mean_nll))
        if self.record_token_nll:
            result["token_nlls"] = list(self.token_nlls)
        return result


def evaluate_steps(steps: Iterable[tuple[torch.Tensor, torch.Tensor | int]]) -> dict:
    accumulator = NLLAccumulator()
    for logits, target in steps:
        accumulator.update(logits, target)
    return accumulator.result()


def evaluate_sequences(
    sequences: Iterable[Iterable[tuple[torch.Tensor, torch.Tensor | int]]],
    *,
    record_token_nll: bool = False,
) -> list[dict]:
    """Evaluate independent held-out sequences without mixing their state.

    Decoder callers can run each fixed token sequence separately and pass the
    resulting records to :func:`compare_many`.  Only scalar target NLLs are
    retained; full-vocabulary logits are never archived.
    """
    results = []
    for steps in sequences:
        accumulator = NLLAccumulator(record_token_nll=record_token_nll)
        for logits, target in steps:
            accumulator.update(logits, target)
        results.append(accumulator.result())
    return results


def aggregate(results: Iterable[dict]) -> dict:
    """Combine independent held-out sequences using token-count weighting."""
    items = tuple(results)
    if not items:
        raise ValueError("Cannot aggregate an empty NLL result set")
    nll_sum = 0.0
    token_count = 0
    token_nlls = []
    have_tokens = all("token_nlls" in item for item in items)
    for item in items:
        if item.get("token_count", 0) <= 0 or item.get("nll_sum") is None:
            raise ValueError("Each NLL result must contain a positive token count and nll_sum")
        nll_sum += float(item["nll_sum"])
        token_count += int(item["token_count"])
        if have_tokens:
            if len(item["token_nlls"]) != item["token_count"]:
                raise ValueError("token_nlls length does not match token_count")
            token_nlls.extend(float(value) for value in item["token_nlls"])
    result = dict(
        nll_sum=nll_sum,
        token_count=token_count,
        average_nll=nll_sum / token_count,
        perplexity=math.exp(nll_sum / token_count),
        sequence_count=len(items),
    )
    if have_tokens:
        result["token_nlls"] = token_nlls
    return result


def compare(reference: dict, candidate: dict) -> dict:
    """Return quality deltas without retaining per-vocabulary logits."""
    if reference["token_count"] != candidate["token_count"]:
        raise ValueError("Reference and candidate token counts differ")
    result = dict(
        token_count=reference["token_count"],
        reference=reference,
        candidate=candidate,
        average_nll_delta=candidate["average_nll"] - reference["average_nll"],
        perplexity_ratio=candidate["perplexity"] / reference["perplexity"],
    )
    if "token_nlls" in reference and "token_nlls" in candidate:
        if len(reference["token_nlls"]) != len(candidate["token_nlls"]):
            raise ValueError("Reference and candidate token-NLL trajectories differ in length")
        deltas = [c - r for r, c in zip(reference["token_nlls"], candidate["token_nlls"])]
        result["token_nll_delta_mean"] = sum(deltas) / len(deltas)
        result["token_nll_delta_max_abs"] = max(abs(value) for value in deltas)
        result["token_nll_delta_count"] = len(deltas)
    return result


def compare_many(reference_sequences: Iterable[dict], candidate_sequences: Iterable[dict]) -> dict:
    """Compare multiple paired sequences and their pooled token-NLL result."""
    references, candidates = tuple(reference_sequences), tuple(candidate_sequences)
    if len(references) != len(candidates):
        raise ValueError("Reference and candidate sequence counts differ")
    paired = [compare(reference, candidate) for reference, candidate in zip(references, candidates)]
    pooled = compare(aggregate(references), aggregate(candidates))
    return dict(sequence_count=len(paired), sequences=paired, pooled=pooled)
