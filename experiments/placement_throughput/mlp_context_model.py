"""Experiment-only MLP estimator with explicit replay context and geometry proxies."""

from dataclasses import asdict
import math
import statistics

from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as production

CONTEXTS = {"single_trace_50": 1, "packed10_trace_50": 10}
BOUNDS = dict(min_dim=512, max_dim=4096, min_hidden=2048, max_hidden=18944)
SCHEMA = "mlp_context_experiment_v1"


def features(candidate, dim, hidden, kind, workers=64):
    if candidate not in production.CANDIDATES:
        raise ValueError("Unknown MLP candidate")
    if kind not in ("bytes", "geometry"):
        raise ValueError("Unknown feature model")
    if (
        type(dim) is not int
        or type(hidden) is not int
        or dim % 32
        or hidden % 32
        or not 512 <= dim <= 4096
        or not 2048 <= hidden <= 18944
        or workers != 64
    ):
        raise ValueError("Outside context-study geometry/worker domain")
    if candidate.grid:
        cores = math.prod(candidate.grid)
        values = [float(cores == n) for n in (2, 4, 8)] + [production.weight_bytes(dim, hidden) / cores / 1e6]
        if kind == "geometry":
            values.append(hidden / 32 / cores)
        return values
    if kind == "bytes":
        return [1.0, production.weight_bytes(dim, hidden) / 1e6]
    # Parallelism proxies, not a claim about the exact auto-selected matmul program.
    gate_cores = min(hidden // 32, workers)
    down_cores = min(dim // 32, workers)
    weight_tiles = dim * hidden / 1024
    return [
        1.0,
        weight_tiles * (2 * 576) / gate_cores / 1e6,
        weight_tiles * 1088 / down_cores / 1e6,
        hidden / 32 / gate_cores,
    ]


def predict(coefficients, context, candidate, dim, hidden, kind):
    if context not in CONTEXTS or context not in coefficients:
        raise ValueError("Unknown or unavailable replay context")
    vector = features(candidate, dim, hidden, kind)
    terms = coefficients[context]
    if not isinstance(terms, dict) or candidate.family not in terms:
        raise ValueError("Invalid context-model coefficient families")
    values = terms[candidate.family]
    if (
        not isinstance(values, list)
        or len(values) != len(vector)
        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)
    ):
        raise ValueError("Invalid context-model coefficients")
    return sum(a * b for a, b in zip(values, vector))


def fit(rows, kind):
    import numpy as np
    from scipy.optimize import nnls

    result = {}
    registry = {c.name: c for c in production.CANDIDATES}
    for context in CONTEXTS:
        result[context] = {}
        for family in ("dram", "l1", "sharded"):
            cases = [r for r in rows if r["context"] == context and registry[r["candidate"]].family == family]
            x = np.array([features(registry[r["candidate"]], r["dim"], r["hidden"], kind) for r in cases])
            y = np.array([r["median_ms"] for r in cases])
            if not np.isfinite(y).all() or not (y > 0).all():
                raise ValueError("Fit latencies must be finite and positive")
            if len(x) == 0 or np.linalg.matrix_rank(x) != x.shape[1]:
                raise ValueError(f"Unidentifiable fit: {context}/{family}/{kind}")
            values, _ = nnls(x / y[:, None], np.ones(len(y)))
            result[context][family] = list(map(float, values))
    return result


def evaluate(rows, coefficients, kind):
    registry = {c.name: c for c in production.CANDIDATES}
    result = {}
    for context in CONTEXTS:
        predictions = []
        for row in rows:
            if row["context"] != context:
                continue
            value = predict(coefficients, context, registry[row["candidate"]], row["dim"], row["hidden"], kind)
            predictions.append(
                dict(row, predicted_ms=value, relative_error=abs(value - row["median_ms"]) / row["median_ms"])
            )
        winners = []
        complete = True
        for pair in sorted({(r["dim"], r["hidden"]) for r in predictions}):
            cases = [r for r in predictions if (r["dim"], r["hidden"]) == pair]
            complete &= {"dram", "l1"}.issubset({r["candidate"] for r in cases})
            selected = min(cases, key=lambda r: (r["predicted_ms"], r["candidate"]))
            best = min(cases, key=lambda r: r["median_ms"])
            winners.append(
                dict(
                    dim=pair[0],
                    hidden=pair[1],
                    predicted=selected["candidate"],
                    measured=best["candidate"],
                    regret=selected["median_ms"] / best["median_ms"] - 1,
                )
            )
        if not predictions:
            raise ValueError("No context evaluation rows")
        result[context] = dict(
            complete=bool(complete),
            max_relative_error=max(r["relative_error"] for r in predictions),
            mean_absolute_relative_error=statistics.mean(r["relative_error"] for r in predictions),
            strict_winner_matches=sum(r["predicted"] == r["measured"] for r in winners),
            max_selection_regret=max(r["regret"] for r in winners),
            winners=winners,
            rows=predictions,
        )
    return result


class Estimator:
    """Explicit diagnostic API. This format is rejected by the production loader."""

    def __init__(self, profile, identity):
        import json

        if profile.get("schema") != SCHEMA or profile.get("kind") != "geometry":
            raise ValueError("Not a geometry context-study profile")
        if profile.get("identity") != identity:
            raise ValueError("Stale or unsupported measurement identity")
        required = {
            "runtime_sha256",
            "arch",
            "worker_grid",
            "mesh",
            "batch",
            "input_dtype",
            "weight_dtypes",
            "projection_dtype",
            "product_dtype",
            "kernel",
            "execution_sources",
            "candidate_registry",
            "phase",
            "padded_height",
        }
        if (
            set(identity) != required
            or identity["arch"] != "wormhole_b0"
            or identity["mesh"] != [1, 1]
            or identity["batch"] != 1
            or not isinstance(identity["runtime_sha256"], str)
            or len(identity["runtime_sha256"]) != 64
            or identity["phase"] != "decode"
            or identity["padded_height"] != 32
            or identity["input_dtype"] != "DataType.BFLOAT16"
            or identity["weight_dtypes"] != ["DataType.BFLOAT4_B", "DataType.BFLOAT4_B", "DataType.BFLOAT8_B"]
            or identity["projection_dtype"] != "DataType.BFLOAT8_B"
            or identity["product_dtype"] != "DataType.BFLOAT8_B"
        ):
            raise ValueError("Unsupported measurement identity fields")
        if identity.get("execution_sources") != production.execution_sources():
            raise ValueError("Stale production execution sources")
        registry = json.loads(json.dumps([asdict(c) for c in production.CANDIDATES]))
        if identity.get("candidate_registry") != registry or identity.get("worker_grid") != [8, 8]:
            raise ValueError("Unsupported candidate registry or worker grid")
        if (
            profile.get("prediction_bounds") != BOUNDS
            or not isinstance(profile.get("coefficients"), dict)
            or set(profile["coefficients"]) != set(CONTEXTS)
        ):
            raise ValueError("Invalid bounds or replay contexts")
        self.profile = profile

    def estimate(self, context, candidate, dim, hidden):
        if self.profile.get("evaluation", {}).get(context, {}).get("passed") is not True:
            raise ValueError("Context did not pass frozen evaluation")
        return predict(self.profile["coefficients"], context, candidate, dim, hidden, "geometry")
