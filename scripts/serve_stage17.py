"""Serve the latest-data website with explicitly enabled stage-17 preview."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from kline_retrieval.api import create_app
from kline_retrieval.config import ProjectConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8017)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    research_path = root / "research/stage17/research_config.json"
    research = json.loads(research_path.read_text(encoding="utf-8"))
    contract = json.loads((root / research["input_contract"]).read_text(encoding="utf-8"))
    config = ProjectConfig(
        data_path=root / contract["database"],
        index_path=root / contract["index_manifests"]["colproj"],
        cnn_index_path=root / contract["index_manifests"]["cnn"],
        cnn_checkpoint_path=root / "data/processed/cnn_stage11/cnn_stage11.pt",
        retrieval_cache_path=root / "data/processed/stage17/website-preview.cache.sqlite3",
        active_symbols=("000001",), price_basis="reconstructed",
        stage17_config_path=research_path,
    )
    # Use an explicit configuration, never inherited old ANN or chart settings.
    app = create_app(config=config)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
