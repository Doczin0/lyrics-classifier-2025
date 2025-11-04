#!/usr/bin/env python
import argparse, yaml, json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lyrics_classifier.trainer import TrainConfig, train_and_select

def main():
    p = argparse.ArgumentParser(description="Train lyrics classifier")
    p.add_argument("--config", type=str, default=str(Path(__file__).parent.parent / "config.yaml"))
    p.add_argument("--dataset", type=str, help="Override dataset path")
    p.add_argument("--export_dir", type=str, help="Override export dir")
    args = p.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.open("r", encoding="utf-8"))
    if args.dataset:
        dataset_path = Path(args.dataset).resolve()
    else:
        dataset_path = Path(cfg["dataset_path"])
        if not dataset_path.is_absolute():
            dataset_path = (SCRIPT_DIR / dataset_path).resolve()
    cfg["dataset_path"] = str(dataset_path)

    export_override = args.export_dir or cfg.get("export_dir", "artifacts")
    export_path = Path(export_override)
    if not export_path.is_absolute():
        export_path = (SCRIPT_DIR / export_path).resolve()
    cfg["export_dir"] = str(export_path)

    stopwords_override = cfg.get("stopwords_path")
    if stopwords_override:
        stopwords_path = Path(stopwords_override)
        if not stopwords_path.is_absolute():
            stopwords_path = (SCRIPT_DIR / stopwords_path).resolve()
        cfg["stopwords_path"] = str(stopwords_path)

    tc = TrainConfig(**cfg)
    out = train_and_select(tc)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
