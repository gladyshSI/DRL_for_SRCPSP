"""Run one scratch or COAML-initialized SRL training session in PyCharm."""

import json
from pathlib import Path

import torch

from rl.actor import DEFAULT_CHECKPOINT
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR
from rl.policy_factory import build_policy
from rl.replay_buffer import DEFAULT_MAX_BYTES, DEFAULT_MAX_ENTRIES
from rl.trainer import SRLTrainer, TrainingConfig, TrainingDataset, _int
from rl.training_checkpoint import RunCheckpoints, load_training_checkpoint


def main(
    dataset_manifest_path: str | Path = DEFAULT_INSTANCE_DIR / "instance_manifest.json",
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    init_mode: str = "scratch", buffer_mode: str = "pretrained", seed: int = 0,
    episodes: int = 2000, job_counts: tuple[int, ...] = (32, 62, 122, 202, 402),
    train_instances_per_size: int | None = None, validation_instances_per_size: int | None = 1,
    batch_size: int = 16, replay_max_entries: int = DEFAULT_MAX_ENTRIES, replay_max_bytes: int = DEFAULT_MAX_BYTES,
    train_scenarios: int = 64, validation_scenarios: int = 512, validation_draw_index: int = 0,
    reward_chunk_size: int = 256, warmup_episodes: int = 20, warmup_critic_updates: int = 1000,
    actor_update_every: int = 2, validate_every: int = 100,
    actor_learning_rate: float = 1e-5, critic_learning_rate: float = 1e-3, polyak_rate: float = 0.005,
    max_grad_norm: float = 1.0, temperature: float = 0.01, n_candidates: int = 16, n_fy_samples: int = 16,
    forward_noise: float = 0.1, backward_noise: float = 0.2, fy_noise: float = 0.1,
    critic_chunk_size: int = 16, max_cached_instances: int = 8,
    device: str | torch.device | None = None, torch_threads: int | None = 1,
    progress: bool = True, project_root: str | Path = PROJECT_ROOT,
    resume_from: str | Path | None = None, save_checkpoints: bool = True,
    output_dir: str | Path | None = None, checkpoint_every: int = 100,
    final_validation: bool = True,
) -> SRLTrainer:
    """Return the live trainer with updated policy, best CPU snapshot and report.

    All settings are ordinary function arguments. init_mode='coaml' fine-tunes
    the pretrained matching actor; scratch initializes it from the same config.
    Save periodic/final continuation checkpoints, best inference bundles and
    JSON reports in a new run directory by default. Resume restores the saved
    training config and dataset selection; episodes means ADDITIONAL episodes.
    Device/software/thread settings must match. final_validation=False permits
    chunks with the same validation schedule as one uninterrupted run.
    """
    _int(episodes, "episodes", 1)
    if type(progress) is not bool:
        raise ValueError("progress must be boolean")
    if type(save_checkpoints) is not bool or type(final_validation) is not bool:
        raise ValueError("save_checkpoints and final_validation must be boolean")
    _int(checkpoint_every, "checkpoint_every", 1)
    previous_threads = torch.get_num_threads()
    if torch_threads is not None:
        torch.set_num_threads(_int(torch_threads, "torch_threads", 1))
    try:
        if resume_from is not None:
            trainer = load_training_checkpoint(resume_from, project_root=project_root, device=device)
        else:
            selected_device = "cpu" if device is None else str(device)
            config = TrainingConfig(seed=seed, batch_size=batch_size, replay_max_entries=replay_max_entries,
                                    replay_max_bytes=replay_max_bytes, train_scenarios=train_scenarios,
                                    validation_scenarios=validation_scenarios, validation_draw_index=validation_draw_index,
                                    reward_chunk_size=reward_chunk_size, warmup_episodes=warmup_episodes,
                                    warmup_critic_updates=warmup_critic_updates, actor_update_every=actor_update_every,
                                    validate_every=validate_every, actor_learning_rate=actor_learning_rate,
                                    critic_learning_rate=critic_learning_rate, polyak_rate=polyak_rate,
                                    max_grad_norm=max_grad_norm, temperature=temperature, n_candidates=n_candidates,
                                    n_fy_samples=n_fy_samples, forward_noise=forward_noise,
                                    backward_noise=backward_noise, fy_noise=fy_noise, critic_chunk_size=critic_chunk_size,
                                    device=selected_device)
            dataset = TrainingDataset(dataset_manifest_path, job_counts=job_counts,
                                      train_instances_per_size=train_instances_per_size,
                                      validation_instances_per_size=validation_instances_per_size,
                                      max_cached_instances=max_cached_instances, project_root=project_root)
            checkpoint = Path(checkpoint_path)
            checkpoint = checkpoint if checkpoint.is_absolute() else Path(project_root) / checkpoint
            policy = build_policy(init_mode, buffer_mode, seed, checkpoint_path=checkpoint, device=selected_device)
            trainer = SRLTrainer(policy, dataset, config)
        writer = RunCheckpoints(trainer, output_dir, checkpoint_every) if save_checkpoints else None
        callback = (lambda event: print(json.dumps(event, allow_nan=False))) if progress else None
        report = trainer.run(episodes, progress=callback, final_validation=final_validation,
                             on_episode_end=None if writer is None else writer.after_episode)
        if writer is not None:
            writer.finish(trainer)
        trainer.saved_run_directory = None if writer is None else writer.directory
        trainer.last_checkpoint_path = None if writer is None else writer.last_checkpoint
        trainer.best_policy_path = None if writer is None else writer.best_policy
        trainer.report_path = None if writer is None else writer.report_path
        print(json.dumps({"stage": report["stage"], "completed_episodes": report["completed_episodes"],
                          "critic_updates": report["critic_updates"], "actor_updates": report["actor_updates"],
                          "best_validation": report["best_validation"],
                          "run_directory": str(trainer.saved_run_directory) if writer else None,
                          "last_checkpoint": str(trainer.last_checkpoint_path) if writer else None}, indent=2, allow_nan=False))
        return trainer
    finally:
        if torch_threads is not None:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    training_session = main()
