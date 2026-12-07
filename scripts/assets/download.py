"""Download or verify one explicitly selected public asset manifest entry."""
import argparse
from uniwave.assets import acquire_asset, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for path in acquire_asset(read_manifest(args.manifest), args.asset, args.output_root, verify_only=args.verify_only):
        print(path)


if __name__ == "__main__":
    main()
