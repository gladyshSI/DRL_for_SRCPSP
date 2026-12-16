"""Evaluate a saved empirical instance on hidden execution directly in PyCharm."""

from dataclasses import asdict
import json
from pathlib import Path

import torch

from rl.actor import DEFAULT_CHECKPOINT, load_pretrained_bundle
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.rewards import (
    SUPPORT_INDEPENDENT_REWARD_VERSION,
    ScheduleEvaluation,
    _integer,
    evaluate_execution_schedule,
    support_independent_reward,
)
from srl.construct_srl_schedule import construct_schedule


def main(
    dataset_manifest_path: str | Path = DEFAULT_INSTANCE_DIR / "instance_manifest.json",
    instance_id: str | None = None,
    job_count: int = 32,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
    n_scenarios: int = 512,
    stream: str = "validation",
    draw_index: int = 0,
    chunk_size: int = 256,
) -> tuple[ScheduleEvaluation, float]:
    """Construct from calibration; print/return hidden-law metrics and reward.

    Without instance_id choose the first job_count instance from the stream's
    split (reward -> train). Explicit IDs override this selection. Repeated
    stream/draw_index/count give paired banks. No data or weights are written.
    All settings are ordinary function arguments for direct use in PyCharm.
    """
    count = _integer(n_scenarios, "n_scenarios", minimum=1)
    draw_index = _integer(draw_index, "draw_index")
    chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
    if stream not in ("reward", "validation", "test"):
        raise ValueError("Execution stream must be reward, validation, or test")
    path = Path(dataset_manifest_path)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    if instance_id is None:
        job_count = _integer(job_count, "job_count", minimum=2)
        data = json.loads(path.read_bytes())
        split = "train" if stream == "reward" else stream
        record = next((r for r in data["records"] if r["split"] == split and r["n_jobs"] == job_count), None)
        if record is None:
            raise ValueError(f"No {job_count}-job instance in the {split} split")
        instance_id = record["instance_id"]
    observed, source = load_prepared_instance(path, instance_id)
    problem = observed.problem
    actor, buffers = load_pretrained_bundle(checkpoint, device=device)
    schedule = construct_schedule(problem, actor, buffers)
    bank = source.sample_execution(count, stream=stream, draw_index=draw_index)
    evaluation = evaluate_execution_schedule(schedule, bank, chunk_size=chunk_size)
    reward = support_independent_reward(evaluation)
    print(json.dumps({"instance_id": observed.instance_id, "split": observed.split,
                      "n_jobs": problem.n_jobs, "n_workers": problem.n_workers,
                      "reward_version": SUPPORT_INDEPENDENT_REWARD_VERSION,
                      "scenario_stream": stream, "scenario_draw_index": draw_index,
                      "evaluation": asdict(evaluation), "reward": reward}, indent=2))
    return evaluation, reward


if __name__ == "__main__":
    main()
