#!/usr/bin/env python3
"""Build aligned EEF16 LeRobot data from corrected RoboDojo HDF5 episodes."""
import argparse
import json

from uniwave.data.robodojo.prepare import prepare
from uniwave.data.robodojo.prepare_depth import prepare_depth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--depth-source-root", help="Align this depth snapshot with the corrected HDF5 source instead of converting RGB")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expected-episodes", type=int, default=3500)
    args = parser.parse_args()
    if args.depth_source_root:
        result = prepare_depth(args.source_root, args.depth_source_root, args.output, args.workers, args.expected_episodes)
    else:
        result = prepare(args.source_root, args.output, args.workers, args.expected_episodes)
    print(json.dumps(result, indent=2))
