"""Prepare empirical observations and hidden duration sources directly in PyCharm."""

import json
from pathlib import Path

from rl.graph_dataset import DEFAULT_MANIFEST, PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, prepare_stochastic_dataset


def main(
    graph_manifest_path: str | Path = DEFAULT_MANIFEST,
    output_dir: str | Path = DEFAULT_INSTANCE_DIR,
    seed: int = 20261019,
    workers_by_size: dict[int, int] | None = None,
    calibration_size: int = 64,
    nominal_range: tuple[int, int] = (5, 10),
    dummy_durations: tuple[int, int] = (0, 0),
    splits: tuple[str, ...] = ("train", "validation", "test"),
    limit_per_split: int | None = None,
) -> dict:
    """Save one target-law instance per selected graph; return its dataset index.

    None limit prepares all graphs. For a pilot choose a small positive limit
    and a distinct output directory. Existing differing artifacts are protected.
    dummy_durations sets deterministic source/sink times; both default to zero.
    """
    manifest = prepare_stochastic_dataset(
        graph_manifest_path, output_dir, seed=seed, workers_by_size=workers_by_size,
        calibration_size=calibration_size, nominal_range=nominal_range, dummy_durations=dummy_durations,
        splits=splits, limit_per_split=limit_per_split,
    )
    output = Path(output_dir)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    print(json.dumps({"instance_manifest": str(output / "instance_manifest.json"),
                      "summary": manifest["summary"], "settings": manifest["settings"]}, indent=2))
    return manifest


if __name__ == "__main__":
    main()
