"""Small headless environment/device/manifest check; no scheduling experiments."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import platform

import torch
from packaging.version import Version
from torch_geometric.nn import GATv2Conv

from gnn_models.link_value_prediction import SimpleLinkValuePredictor
from rl.experiment_config import DEFAULT_CONFIG, experiment_plan, load_experiment_config
from rl.graph_dataset import PROJECT_ROOT
from rl.matching_adapter import solve_progress_matching


def main(config_path=DEFAULT_CONFIG, *, device=None, project_root=PROJECT_ROOT):
    config = load_experiment_config(config_path, project_root=project_root)
    selected = torch.device(config.device if device is None else device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Request a Slurm GPU and use singularity exec --nv with a CUDA-enabled Torch build.")
    if Version(torch.__version__).base_version != "2.8.0":
        raise RuntimeError("The supported reference is torch 2.8.0; install the matching CPU/CUDA wheel in the cluster venv")
    # Import-time dependencies of the reused matching oracle must all be present.
    import sklearn
    from torch.utils.tensorboard import SummaryWriter
    plan = experiment_plan(config, project_root=project_root)
    data = config.dataset(project_root)
    loaded = []
    for split, ids in (("train", data.train_ids), ("validation", data.validation_ids)):
        seen_sizes = set()
        for instance_id in ids:
            row = data._rows[instance_id]
            if row["n_jobs"] in seen_sizes:
                continue
            observed, _ = data.load(instance_id, split=split)
            seen_sizes.add(row["n_jobs"])
            loaded.append({"split": split, "n_jobs": observed.problem.n_jobs, "n_workers": observed.problem.n_workers})
    devices = [selected.index or 0] if selected.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(0)
        model = SimpleLinkValuePredictor(GATv2Conv, 12, 8, 8, 2, edge_dim=6, heads=2).to(selected)
        x = torch.ones((4, 12), device=selected)
        edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], device=selected)
        z = model(x, edges, edge_attr=torch.zeros((4, 6), device=selected))
        scores, _ = model.score_and_value(z[:2], z[2:])
        scores.sum().backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite tiny-GNN gradients")
        action = solve_progress_matching(torch.tensor([0, 0, 1, 1]), torch.tensor([2, 3, 2, 3]), torch.ones(4))
        if int(action.sum()) != 2:
            raise RuntimeError("CPU matching oracle check failed")
    packages = {}
    for package in ("torch", "torch-geometric", "numpy", "scipy", "scikit-learn", "pandas", "plotly", "tensorboard", "tb-nightly"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"stage": "cluster_preflight", "tiny_gnn_backward": "passed", "cpu_matching": "passed",
            "device": str(selected), "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
            "python": platform.python_version(), "packages": packages, "checked_instances": loaded,
            "config_sha256": config.sha256, "task_count": plan["task_count"], "no_training_episodes": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--device")
    args = parser.parse_args()
    print(json.dumps(main(args.config, device=args.device), indent=2, allow_nan=False), flush=True)
