"""Score annotated time-series breakpoints or point cloud changes from JSON."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.core import read_json, sha256_file, write_json
from evaluation.structured_change import score_events, score_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("events", "points"))
    parser.add_argument("prediction", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tolerance-days", type=int)
    args = parser.parse_args()
    if (args.kind == "events") != (args.tolerance_days is not None):
        parser.error("Specify --tolerance-days for events only")
    if args.output.resolve() in {args.prediction.resolve(), args.reference.resolve()}:
        parser.error("The output must be separate from both input files")
    predicted, expected = read_json(args.prediction), read_json(args.reference)
    score = (score_events(predicted, expected, args.tolerance_days) if args.kind == "events"
             else score_points(predicted, expected))
    write_json(args.output, {"kind": args.kind, "scores": score,
                             "prediction_sha256": sha256_file(args.prediction),
                             "reference_sha256": sha256_file(args.reference)})


if __name__ == "__main__":
    main()
