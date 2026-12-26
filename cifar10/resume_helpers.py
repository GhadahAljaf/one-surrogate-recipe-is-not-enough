"""Helpers that let the released training code continue after an interrupted session.

prepare_released_code.py copies this file into the clone of the released code and adds the calls to it. A run that is
never interrupted trains exactly as it does without these helpers.
"""
import ast
import datetime
import json
import os
import random
import tempfile

import numpy as np
import ray.train
import torch
from ray.train import Checkpoint

ROOT = os.path.dirname(os.path.abspath(__file__))
RUN_KEYS = ("arch", "optim", "sched", "lr", "momentum", "weight_decay", "scheduler_param", "dropout", "trial_seed",
            "epochs", "batch_size", "datasplit", "dirichlet_alpha", "node_id", "node_count", "dataset_seed")


# ---------------------------------------------------------------- which members are trained (training_pipeline.py)
def finished_members(args):
    """Members that are logged as successful, trained for all epochs and saved."""
    log = f"data/ray_logs/{args.output_file}.log"
    done = set()
    if not os.path.isfile(log):
        return done
    for line in open(log):
        if not (line.startswith("{") and "'SUCCESS'" in line):
            continue
        entry = ast.literal_eval(line.strip())
        config = entry["config"]
        history = os.path.join(os.path.dirname(entry["path"]), "result.json")
        reports = sum(1 for row in open(history) if row.strip()) if os.path.isfile(history) else 0
        # the final training reports once every ten epochs
        if 10 * reports >= int(config["epochs"]) and os.path.isfile(os.path.join(entry["path"], "model.pt")):
            done.add((entry["round"], config["node_count"], config["node_id"], config["datasplit"]))
    return done


def skip_reason(args, round, node_count, node_id, data_split):
    """Why this member is not trained now, or None. The members have already been drawn when this is called, so the
    draws of later rounds stay the same."""
    if os.environ.get("DRY_RUN") == "1":
        return "dry run"
    target = os.environ.get("TARGET_ROUNDS")
    if target is None:
        raise SystemExit("Set TARGET_ROUNDS to the rounds that should be trained, for example TARGET_ROUNDS=1")
    if round not in {int(r) for r in target.split(",")}:
        return "other round"
    if (round, node_count, node_id, data_split) in finished_members(args):
        return "finished"
    return None


# --------------------------------------------------------------------------------- the two tuning stages (train.py)
def run_name(args):
    return (f"{args.output.split(',')[0]}_round{args.round}_N{args.node_count}_node{args.node_id}"
            f"_it{args.iteration}")


def cached_stage(stage, tune_stage):
    """Save the configuration that a tuning stage returns and reuse it if the same member reaches the stage again.

    The released code seeds all random number generators before every stage, so the next stage starts from the same
    state as in an uninterrupted run.
    """
    def plain(value):
        if hasattr(value, "item"):                      # NumPy scalar
            return value.item()
        raise TypeError(type(value).__name__)           # a search space: the released code skipped this stage

    def wrapped(args, *more, **options):
        member = {"arch": args.architecture, "optim": args.optimizer, "sched": args.scheduler,
                  "data_split": args.data_split, "dirichlet_alpha": args.dirichlet_alpha}
        path = os.path.join(ROOT, "data", "stage_cache", f"{run_name(args)}_{stage}.json")
        if os.path.isfile(path):
            saved = json.load(open(path))
            if saved["member"] == member:
                print(f"{stage} of {run_name(args)}: using the result saved on {saved['time']}", flush=True)
                return saved["config"]
            print(f"{path} belongs to another member and is ignored", flush=True)
        config = tune_stage(args, *more, **options)
        try:
            text = json.dumps({"member": member, "config": config, "time": datetime.datetime.now().isoformat()},
                              default=plain)
        except TypeError:
            return config
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
        return config
    return wrapped


# -------------------------------------------------------------------------- the final training of 200 epochs (train.py)
def state_path(args):
    return os.path.join(ROOT, "data", "final_state", run_name(args) + ".pt")


def run_config(config):
    return {k: config.get(k) for k in RUN_KEYS}


def resume_final_training(args, config, net, optimizer, scheduler):
    """Load the saved state of this member, if there is one. Returns the number of finished epochs and the history.

    The earlier reports are sent to Ray again, together with the best checkpoints, so that Ray selects the same
    checkpoint as in an uninterrupted run.
    """
    history = {"reports": [], "best": {}}
    path = state_path(args)
    if not os.path.isfile(path):
        return 0, history
    saved = torch.load(path, map_location="cpu")
    if saved["config"] != run_config(config):
        print(f"{path} belongs to another configuration and is ignored", flush=True)
        return 0, history
    for report in saved["reports"]:
        if report["epoch"] in saved["best"]:
            with tempfile.TemporaryDirectory() as folder:
                torch.save(saved["best"][report["epoch"]], os.path.join(folder, "model.pt"))
                torch.save({"epoch": report["epoch"]}, os.path.join(folder, "extra_state.pt"))
                ray.train.report(report["metrics"], checkpoint=Checkpoint.from_directory(folder))
        else:
            ray.train.report(report["metrics"])
    net.load_state_dict(saved["net"])
    optimizer.load_state_dict(saved["optimizer"])
    if scheduler is not None and saved["scheduler"] is not None:
        scheduler.load_state_dict(saved["scheduler"])
    torch.set_rng_state(saved["rng"]["torch"])
    if saved["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
    np.random.set_state(saved["rng"]["numpy"])
    random.setstate(saved["rng"]["random"])
    print(f"Final training continues at epoch {saved['epoch'] + 1}", flush=True)
    return saved["epoch"], {"reports": saved["reports"], "best": saved["best"]}


def save_final_training(args, config, net, optimizer, scheduler, epoch, metrics, history):
    """Save the training state after a report, with the three best checkpoints that the released code keeps."""
    history["reports"].append({"epoch": epoch, "metrics": dict(metrics)})
    keep = {r["epoch"] for r in sorted(history["reports"], key=lambda r: float(r["metrics"]["loss"]))[:3]}
    history["best"] = {e: weights for e, weights in history["best"].items() if e in keep}
    if epoch in keep:
        history["best"][epoch] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    state = {"config": run_config(config), "epoch": epoch, "net": net.state_dict(),
             "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict() if scheduler is not None else None,
             "rng": {"torch": torch.get_rng_state(),
                     "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                     "numpy": np.random.get_state(), "random": random.getstate()},
             "reports": history["reports"], "best": history["best"]}
    path = state_path(args)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
