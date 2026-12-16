"""Compare COAML and untrained scratch actors directly in PyCharm."""

import json
from pathlib import Path

import torch

from rl.actor import DEFAULT_CHECKPOINT
from rl.baselines import compare_initializations, save_baseline_report
from rl.instance_dataset import DEFAULT_INSTANCE_DIR
from rl.rewards import _integer


def main(
    dataset_manifest_path: str | Path = DEFAULT_INSTANCE_DIR / "instance_manifest.json",
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    job_counts: tuple[int, ...] = (32, 62),
    instances_per_size: int = 1,
    seeds: tuple[int, ...] = (0,),
    buffer_modes: tuple[str, ...] = ("pretrained", "zero"),
    n_scenarios: int = 512,
    draw_index: int = 0,
    chunk_size: int = 256,
    device: str | torch.device = "cpu",
    output_path: str | Path | None = None,
    torch_threads: int | None = 1,
) -> dict:
    """Save and return paired validation results; all settings are arguments.

    Defaults evaluate one 32-job and one 62-job validation instance, both buffer
    settings, COAML and scratch seed zero, using 512 shared scenarios per case.
    None output_path creates a unique JSON under data/structured_rl/baselines.
    No SRL learning occurs. The previous PyTorch thread setting is restored.
    """
    previous_threads = torch.get_num_threads()
    if torch_threads is not None:
        torch.set_num_threads(_integer(torch_threads, "torch_threads", minimum=1))
    try:
        report = compare_initializations(
            dataset_manifest_path, checkpoint_path=checkpoint_path, job_counts=job_counts,
            instances_per_size=instances_per_size, seeds=seeds, buffer_modes=buffer_modes,
            n_scenarios=n_scenarios, draw_index=draw_index, chunk_size=chunk_size, device=device,
        )
    finally:
        if torch_threads is not None:
            torch.set_num_threads(previous_threads)
    path = save_baseline_report(report, output_path)
    print(json.dumps({"report_path": str(path), "stage": report["stage"],
                      "settings": report["settings"], "summaries": report["summaries"],
                      "paired_comparisons": report["paired_comparisons"]}, indent=2))
    return report


if __name__ == "__main__":
    main()
