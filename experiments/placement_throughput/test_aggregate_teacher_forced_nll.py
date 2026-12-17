import json

import pytest

from experiments.placement_throughput.aggregate_teacher_forced_nll import main


def test_aggregate_cli_pools_paired_sequences(tmp_path, capsys):
    references, candidates = [], []
    for index, (reference_nll, candidate_nll) in enumerate(((0.2, 0.21), (0.4, 0.39))):
        reference = tmp_path / f"reference-{index}.json"
        candidate = tmp_path / f"candidate-{index}.json"
        reference.write_text(json.dumps({"nll_sum": reference_nll, "token_count": 1,
                                         "average_nll": reference_nll, "perplexity": 1.0}))
        candidate.write_text(json.dumps({"nll_sum": candidate_nll, "token_count": 1,
                                         "average_nll": candidate_nll, "perplexity": 1.0}))
        references.append(str(reference))
        candidates.append(str(candidate))
    main(["--reference", *references, "--candidate", *candidates])
    result = json.loads(capsys.readouterr().out)
    assert result["sequence_count"] == 2
    assert result["pooled"]["token_count"] == 2
    assert result["pooled"]["average_nll_delta"] == pytest.approx(0.0)
