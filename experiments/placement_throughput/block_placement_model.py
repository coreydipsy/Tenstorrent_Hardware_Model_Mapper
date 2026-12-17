"""Small dependency-free fitting/reporting helpers for the hardware study.

These predictors describe full-model end-to-end TPOT, not kernel bandwidth.
"""

import math
import statistics


def _samples(points):
    if len(points) < 2 or any(not math.isfinite(x) or x < 0 or not math.isfinite(y) or y <= 0 for x, y in points):
        raise ValueError("Need at least two finite, positive timing observations")


def fit_terms(points, affine):
    _samples(points)
    # Relative residuals keep long contexts from dominating the fit.
    weights = [1 / y**2 for _, y in points]
    s0 = sum(weights)
    sx = sum(w * x for w, (x, _) in zip(weights, points))
    sy = sum(w * y for w, (_, y) in zip(weights, points))
    xx = sum(w * x * x for w, (x, _) in zip(weights, points))
    xy = sum(w * x * y for w, (x, y) in zip(weights, points))
    options = [(sy / s0, 0.0)]
    if affine:
        if xx:
            options.append((0.0, xy / xx))
        det = s0 * xx - sx * sx
        if det > 1e-15 * max(s0 * xx, 1e-300):
            a, b = (sy * xx - sx * xy) / det, (s0 * xy - sx * sy) / det
            if a >= 0 and b >= 0:
                options.append((a, b))
    a, b = min(options, key=lambda ab: sum(((ab[0] + ab[1] * x) / y - 1) ** 2 for x, y in points))
    # Positive intercept is needed for profiles; a tiny floor only affects a boundary NNLS solution.
    return dict(intercept_ms=max(a, 1e-12), ms_per_mb=b)


def predict(terms, feature):
    return terms["intercept_ms"] + terms["ms_per_mb"] * feature


def fit_candidate(points):
    _samples(points)
    if len({x for x, _ in points}) < 3:
        raise ValueError("Need at least three distinct development contexts")
    errors = {}
    for affine in (False, True):
        errors[affine] = sum(
            abs(predict(fit_terms(points[:i] + points[i + 1 :], affine), x) / y - 1) for i, (x, y) in enumerate(points)
        ) / len(points)
    affine = errors[True] < errors[False] - 1e-12
    return fit_terms(points, affine), dict(
        formula="affine" if affine else "constant",
        constant_cv_error=errors[False],
        affine_cv_error=errors[True],
    )


def comparison(profile, rows, contexts):
    """Rows must contain every eligible candidate for each held-out context."""
    results = []
    eligible = set(profile["coefficients"])
    if {r["prompt_length"] for r in rows} != set(contexts):
        raise ValueError("Missing or unexpected held-out contexts")
    if any(r["candidate"] not in eligible | {"automatic"} for r in rows):
        raise ValueError("Unexpected candidate in held-out results")
    for context in sorted(contexts):
        cases = [r for r in rows if r["prompt_length"] == context]
        features = {r["feature_mb"] for r in cases}
        if len(features) != 1:
            raise ValueError("Held-out candidates used different history features")
        feature = features.pop()
        predictions = {name: predict(terms, feature) for name, terms in profile["coefficients"].items()}
        choice = min(predictions, key=lambda name: (predictions[name], name))
        measured = {}
        for name in eligible | {"automatic"}:
            samples = [r["tpot_ms"] for r in cases if r["candidate"] == name]
            repetitions = [r["repetition"] for r in cases if r["candidate"] == name]
            if (
                len(samples) not in (3, 5)
                or sorted(repetitions) != list(range(len(samples)))
                or any(not math.isfinite(v) or v <= 0 for v in samples)
            ):
                raise ValueError(f"Need three or five distinct passing repetitions for {name}/{context}")
            measured[name] = statistics.median(samples)
        if any(r["decision"]["candidate"] != choice for r in cases if r["candidate"] == "automatic"):
            raise ValueError("Automatic runs did not execute the frozen model's predicted choice")
        best = min(eligible, key=lambda name: (measured[name], name))
        regret = measured["automatic"] / measured[best] - 1
        # Pooled range is deliberately conservative with only 3-5 independent samples.
        selected_values = [r["tpot_ms"] for r in cases if r["candidate"] == "automatic"]
        best_values = [r["tpot_ms"] for r in cases if r["candidate"] == best]
        lower = min(selected_values) / max(best_values) - 1
        upper = max(selected_values) / min(best_values) - 1
        inconclusive = lower <= 0.03 < upper
        accepted_close = regret <= 0.03
        results.append(
            dict(
                prompt_length=context,
                predicted_choice=choice,
                measured_best=best,
                median_regret=regret,
                observed_regret_range=[lower, upper],
                inconclusive=inconclusive,
                # A pooled range crossing the threshold is uncertainty, not a
                # clear failure.  Promote measured near-ties while retaining
                # the uncertainty signal for reporting and future studies.
                selection_status=("accepted_close" if accepted_close and inconclusive
                                  else "clear_pass" if accepted_close
                                  else "clear_miss"),
                accepted_close=accepted_close,
                passed=accepted_close,
                candidate_prediction_errors={name: abs(predictions[name] / measured[name] - 1) for name in eligible},
            )
        )
    return dict(
        passed=bool(results) and all(r["passed"] for r in results),
        acceptance_policy="measured_regret <= 3%; inconclusive ranges are retained as metadata",
        workloads=results,
    )


def capability_comparison(rows, predictions, contexts, candidates=None, regret_limit=0.05):
    """Compare a profile-free prediction with capability-study timings.

    ``rows`` are timing results from execution-pass candidates.  Unlike
    :func:`comparison`, this deliberately does not require a validated profile
    or an ``automatic`` run: exploratory studies may include numerically
    discrepant candidates as long as execution, placement, and trace gates
    passed.  ``predictions`` may be one candidate-to-score mapping shared by
    all contexts or a mapping from context to such a mapping.
    """
    rows = list(rows)
    contexts = tuple(contexts)
    if not contexts or any(type(context) is not int or context <= 0 for context in contexts):
        raise ValueError("contexts must contain positive integer prompt lengths")
    discovered = {row.get("candidate") for row in rows}
    names = tuple(candidates or sorted(discovered))
    if not names or set(names) != discovered:
        raise ValueError("candidate set must exactly match timing rows")

    def prediction_for(context):
        if context in predictions:
            result = predictions[context]
        else:
            result = predictions
        if set(result) != set(names):
            raise ValueError(f"Missing or unexpected predictions for context {context}")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in result.values()):
            raise ValueError("predictions must be finite numeric values")
        return result

    workloads = []
    for context in contexts:
        cases = [row for row in rows if row.get("prompt_length") == context]
        measured = {}
        for name in names:
            samples = [row.get("tpot_ms") for row in cases if row.get("candidate") == name]
            repetitions = sorted(row.get("repetition") for row in cases if row.get("candidate") == name)
            if len(samples) not in (3, 5) or repetitions != list(range(len(samples))):
                raise ValueError(f"Need three or five distinct passing repetitions for {name}/{context}")
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value <= 0 for value in samples):
                raise ValueError(f"Invalid timing sample for {name}/{context}")
            measured[name] = statistics.median(samples)
        predicted = prediction_for(context)
        predicted_choice = min(names, key=lambda name: (predicted[name], name))
        measured_best = min(names, key=lambda name: (measured[name], name))
        regret = measured[predicted_choice] / measured[measured_best] - 1
        workloads.append(dict(
            prompt_length=context,
            predicted_choice=predicted_choice,
            measured_best=measured_best,
            measured_medians=measured,
            predicted_scores=dict(predicted),
            regret=regret,
            passed=regret <= regret_limit,
            regret_limit=regret_limit,
        ))
    return dict(
        passed=bool(workloads) and all(workload["passed"] for workload in workloads),
        candidates=list(names),
        workloads=workloads,
        regret_limit=regret_limit,
    )
