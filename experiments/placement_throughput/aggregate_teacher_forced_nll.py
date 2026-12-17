"""Pool paired teacher-forced NLL result files from independent sequences.

Each decoder invocation still scores one fixed target sequence.  This small
utility combines several paired invocations without retaining logits or
changing the decoder/performance path:

    python aggregate_teacher_forced_nll.py \
      --reference dram-1.json dram-2.json \
      --candidate l1-1.json l1-2.json \
      --output l1-vs-dram.json
"""

import argparse
import json
from pathlib import Path

try:
    from .teacher_forced_nll import compare_many
except ImportError:  # direct script invocation
    from teacher_forced_nll import compare_many


def load_results(paths):
    results = []
    for path in paths:
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict):
            raise ValueError(f"NLL result must be a JSON object: {path}")
        results.append(value)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", nargs="+", required=True, help="DRAM/reference result JSON files")
    parser.add_argument("--candidate", nargs="+", required=True, help="paired L1/candidate result JSON files")
    parser.add_argument("--output", type=Path, help="optional output JSON path")
    args = parser.parse_args(argv)
    if len(args.reference) != len(args.candidate):
        parser.error("--reference and --candidate must contain the same number of files")
    result = compare_many(load_results(args.reference), load_results(args.candidate))
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    else:
        print(encoded, end="")
    return result


if __name__ == "__main__":
    main()
