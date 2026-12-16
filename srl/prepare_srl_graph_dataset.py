"""Prepare approved-source graph splits directly from PyCharm."""

import json
from pathlib import Path

from rl.graph_dataset import DEFAULT_MANIFEST, build_graph_manifest, save_graph_manifest


def main(seed: int = 20261019, output_path: str | Path = DEFAULT_MANIFEST) -> dict:
    """Build/save graph provenance and split metadata, print counts, and return it.

    Relative output paths resolve from the project root. A changed existing
    manifest is not overwritten: choose another output_path for another split.
    This creates no durations, workers, scenarios, or synthetic precedence.
    """
    manifest = build_graph_manifest(seed=seed)
    path = save_graph_manifest(manifest, output_path)
    print(json.dumps({"manifest_path": str(path), "summary": manifest["summary"],
                      "strata": manifest["strata"]}, indent=2))
    return manifest


if __name__ == "__main__":
    main(seed=20261019, output_path=DEFAULT_MANIFEST)
