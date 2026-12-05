"""Command-line entry points for calibration, fitting and checkpoint export."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import time

import torch

from .adapters import capture_dense, dense_snapshot, from_recipe
from .artifacts import export_gptq, new_directory, write_bundle
from .fit import FitConfig


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _record_resources(directory, command, device):
    started = time.monotonic()
    target = torch.device(device)
    metrics = {"command": command, "device": str(target), "host_platform": platform.system(),
               "accelerator": None, "peak_torch_allocated_bytes": None,
               "peak_torch_reserved_bytes": None, "peak_process_rss_bytes": None}
    if target.type == "cuda":
        metrics["accelerator"] = torch.cuda.get_device_name(target)
        torch.cuda.reset_peak_memory_stats(target)
    yield
    if target.type == "cuda":
        torch.cuda.synchronize(target)
        metrics["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated(target)
        metrics["peak_torch_reserved_bytes"] = torch.cuda.max_memory_reserved(target)
    metrics["wall_seconds"] = time.monotonic() - started
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        metrics["peak_process_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    (directory / "resources.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ptqr", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dense = commands.add_parser("quantize", help="Capture inputs and fit a floating dense decoder")
    dense.add_argument("model", help="Local checkpoint directory or Hugging Face model ID")
    dense.add_argument("--revision", help="Hub revision, resolved to a commit before calibration")
    dense.add_argument("--data", required=True, type=Path, help="Split-labeled text JSONL")
    dense.add_argument("--target", choices=("native", "vllm", "sglang"), default="native")
    dense.add_argument("--mode", choices=("strict", "rounding", "scales", "rtn"), default="strict")
    dense.add_argument("--group-size", type=int, choices=(32, 64, 128), default=128)
    dense.add_argument("--steps", type=int, default=100)
    dense.add_argument("--scale-init", choices=("absmax", "activation-mse"), default="absmax")
    dense.add_argument("--dither", type=float, default=1.0, help="Initial decision-noise width")
    dense.add_argument("--optimizer", choices=("adam", "actgra"), default=FitConfig.optimizer,
                       help="Optimizer for trainable rounding scores")
    dense.add_argument("--actgra-rank", type=int, default=FitConfig.actgra_rank,
                       help="Maximum dimension of the activation basis")
    dense.add_argument("--actgra-refresh", type=int, default=FitConfig.actgra_refresh,
                       help="Updates between activation-basis fits")
    dense.add_argument("--capture-rows", type=int, default=512, help="Per projection per split")
    dense.add_argument("--max-length", type=int, default=1024, help="Tokens per document")
    dense.add_argument("--seed", type=int, default=42)
    recipe = commands.add_parser("fit", help="Fit named matrices and calibration inputs from a recipe")
    recipe.add_argument("recipe", type=Path)
    export = commands.add_parser("export", help="Pack an existing dense fit as a full GPTQ v1 checkpoint")
    export.add_argument("bundle", type=Path)
    export.add_argument("--source", type=Path, required=True, help="Original local floating checkpoint")
    export.add_argument("--target", choices=("vllm", "sglang"), required=True)
    for command in (dense, recipe, export):
        command.add_argument("--out", required=True, type=Path, help="A new output directory")
    for command in (dense, recipe):
        command.add_argument("--device", default="cpu", help="PyTorch device for capture or fitting")
    args = parser.parse_args(argv)

    with new_directory(args.out) as stage, _record_resources(
        stage, args.command, getattr(args, "device", "cpu")
    ):
        if args.command == "export":
            export_gptq(args.source, args.bundle, stage, args.target)
        elif args.command == "fit":
            source, config, projections = from_recipe(args.recipe)
            write_bundle(projections, {**source, "recipe_sha256": _sha256(args.recipe)},
                         config, stage, args.device)
        else:
            directory, source = dense_snapshot(args.model, args.revision)
            config = FitConfig(group_size=args.group_size, mode=args.mode, steps=args.steps, seed=args.seed,
                               scale_init=args.scale_init, dither=args.dither, optimizer=args.optimizer,
                               actgra_rank=args.actgra_rank, actgra_refresh=args.actgra_refresh)
            source.update(config_sha256=_sha256(directory / "config.json"),
                          calibration_sha256=_sha256(args.data), capture_rows=args.capture_rows,
                          max_length=args.max_length)
            projections = capture_dense(directory, args.data, config, limit=args.capture_rows,
                                        max_length=args.max_length, device=args.device)
            if args.target == "native":
                write_bundle(projections, source, config, stage, args.device)
            else:
                with TemporaryDirectory(dir=stage.parent) as tmp:
                    bundle = Path(tmp)
                    write_bundle(projections, source, config, bundle, args.device)
                    export_gptq(directory, bundle, stage, args.target)
    print(args.out)
