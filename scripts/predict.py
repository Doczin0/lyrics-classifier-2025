#!/usr/bin/env python
import argparse, json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lyrics_classifier.component import LyricsClassifier

def main():
    p = argparse.ArgumentParser(description="Predict using saved artifact")
    p.add_argument("--artifact_dir", type=str, required=True)
    p.add_argument("--texts", type=str, nargs="+", required=True, help="One or more lyrics snippets")
    args = p.parse_args()

    clf = LyricsClassifier(args.artifact_dir)
    out = clf.predict(args.texts)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
