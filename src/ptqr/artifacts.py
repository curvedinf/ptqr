"""Portable fit artifacts and dense GPTQ v1 checkpoint writers."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from .adapters import DECODER_SUFFIXES
from .fit import fit_matrix


@contextmanager
def new_directory(destination):
    """Publish the completed directory on the same filesystem."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".ptqr-") as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def _digest(tensor):
    """Hash the exact source dtype and shape along with its contiguous CPU bytes."""
    tensor = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
    h.update(memoryview(tensor.view(torch.uint8).numpy()).cast("B"))
    return h.hexdigest()


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read_audited(path, reference, bits, group):
    """Verify the actual on-disk payload against the frozen input, in row tiles."""
    raw = load_file(path)
    packed, scales = raw["codes"], raw["scales"]
    rows, width = reference.shape
    if (scales.dtype != torch.float16 or scales.shape != (rows, width // group)
            or not torch.isfinite(scales).all() or not (scales > 0).all()):
        raise ValueError(f"Invalid group scales in {path.name}")
    if bits == 4 and packed.dtype == torch.uint8 and packed.shape == (rows, width // 2):
        unsigned = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(rows, width)
        signed = unsigned.to(torch.int8) - 8
        bounds = (-8, 7)
    elif bits == 8 and packed.dtype == torch.int8 and packed.shape == (rows, width):
        signed, bounds = packed, (-127, 127)
    else:
        raise ValueError(f"Invalid packed codes in {path.name}")
    for start in range(0, rows, 64):
        window = slice(start, start + 64)
        source = reference[window].detach().to(device="cpu", dtype=torch.float64)
        z = (source.unflatten(1, (-1, group)) / scales[window, :, None].double()).clamp(*bounds)
        q = signed[window].unflatten(1, (-1, group))
        if not ((q == z.floor()) | (q == z.ceil())).all():
            raise ValueError(f"Serialized rounding audit failed for {path.name} near row {start}")
    return signed, scales


def write_bundle(projections, source, config, directory, device):
    start = time.monotonic()
    entries = {}
    for projection in projections:
        name = projection.name
        if not name or name in entries:
            raise ValueError(f"Repeated or empty projection name {name!r}")
        result = fit_matrix(projection.weight, projection.training, projection.validation,
                            config, device=device)
        if result.bits == 4:
            if result.codes.shape[1] % 2:
                raise ValueError("Packed INT4 needs an even input width")
            lanes = (result.codes + 8).to(torch.uint8)
            payload = lanes[:, ::2] | (lanes[:, 1::2] << 4)
        else:
            payload = result.codes
        filename = f"projection-{len(entries):05d}.safetensors"
        save_file({"codes": payload, "scales": result.scales}, directory / filename)
        _read_audited(directory / filename, projection.weight, result.bits, result.group_size)
        entries[name] = {"file": filename, "shape": list(result.codes.shape),
                         "source_sha256": _digest(projection.weight), **result.metrics}
    if not entries:
        raise ValueError("The adapter yielded no projections")
    _write_json(directory / "ptqr.json",
                {"format": "ptqr-matrices-v1", "source": source, "fit": asdict(config),
                 "device": str(device), "torch_version": str(torch.__version__),
                 "fit_and_write_seconds": time.monotonic() - start, "projections": entries})


def _pack_eight(values):
    """Pack the last dimension little-nibble-first into signed INT32 carriers."""
    lanes = values.to(torch.int64).unflatten(-1, (-1, 8))
    shifts = torch.arange(8, dtype=torch.int64) * 4
    return (lanes << shifts).sum(-1).to(torch.int32).contiguous()


def _gptq_tensors(path, reference, entry, group):
    if _digest(reference) != entry["source_sha256"]:
        raise ValueError(f"Source tensor differs from the fit for {entry['file']}")
    rows, width = reference.shape
    if list(reference.shape) != entry["shape"] or rows % 8 or width % 8 or width % group:
        raise ValueError("Incompatible dense INT4 layout")
    signed, scales = _read_audited(path, reference, 4, group)
    unsigned = (signed + 8).to(torch.uint8)
    groups = width // group
    return {"qweight": _pack_eight(unsigned).T.contiguous(),
            "qzeros": torch.full((groups, rows // 8), 0x77777777, dtype=torch.int32),
            "scales": scales.T.contiguous(), "g_idx": torch.arange(width, dtype=torch.int32) // group}


def _verify_gptq_shard(path, members, bundle, group):
    """Unpack engine-format words from disk and compare them with the audited native file."""
    shifts = torch.arange(8, dtype=torch.int64) * 4
    with safe_open(path, framework="pt", device="cpu") as shard:
        for name, entry in members.items():
            native = load_file(bundle / entry["file"])
            rows, width = entry["shape"]
            words = shard.get_slice(name + ".qweight")
            scales = shard.get_tensor(name + ".scales")
            zeros = shard.get_tensor(name + ".qzeros")
            groups = shard.get_tensor(name + ".g_idx")
            expected_groups = torch.arange(width, dtype=torch.int32) // group
            if (words.get_shape() != [width // 8, rows]
                    or not torch.equal(scales.T, native["scales"])
                    or zeros.shape != (width // group, rows // 8) or not (zeros == 0x77777777).all()
                    or not torch.equal(groups, expected_groups)):
                raise ValueError(f"GPTQ scale, group or layout mismatch for {name}")
            for start in range(0, rows, 64):
                window = slice(start, start + 64)
                lanes = (words[:, window].T.to(torch.int64)[..., None] >> shifts) & 15
                lanes = lanes.to(torch.uint8).flatten(1)
                bytes_read = lanes[:, ::2] | (lanes[:, 1::2] << 4)
                if not torch.equal(bytes_read, native["codes"][window]):
                    raise ValueError(f"GPTQ code mismatch for {name} near row {start}")


def export_gptq(source, bundle, directory, target):
    """Write the same dense GPTQ v1 layout for vLLM and SGLang."""
    if target not in ("vllm", "sglang"):
        raise ValueError("Expected vllm or sglang")
    record = json.loads((bundle / "ptqr.json").read_text())
    settings = record["fit"]
    group = settings["group_size"]
    if (record["format"] != "ptqr-matrices-v1" or settings["activation"] != "float"
            or settings["bits"] != 4 or group not in (32, 64, 128)):
        raise ValueError("The dense GPTQ writer requires float-input INT4 and groups of 32, 64 or 128")
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] not in ("llama", "mistral", "qwen2") or config.get("quantization_config"):
        raise ValueError("Expected an ordinary floating dense Llama, Mistral or Qwen2 source")
    config_hash = record["source"].get("config_sha256")
    if config_hash and hashlib.sha256((source / "config.json").read_bytes()).hexdigest() != config_hash:
        raise ValueError("Source config differs from the one used during calibration")
    expected = {f"model.layers.{idx}.{suffix}" for idx in range(config["num_hidden_layers"])
                for suffix in DECODER_SUFFIXES}
    selected = record["projections"]
    if set(selected) != expected:
        raise ValueError("Dense GPTQ export requires every attention and MLP projection in every block")
    original_index = source / "model.safetensors.index.json"
    shards = (set(json.loads(original_index.read_text())["weight_map"].values())
              if original_index.is_file() else {"model.safetensors"})
    index, converted, total_bytes = {}, set(), 0
    for shard in sorted(shards):
        if not re.fullmatch(r"[\w.-]+\.safetensors", shard):
            raise ValueError(f"Unexpected shard name {shard!r}")
        tensors, members = {}, {}
        with safe_open(source / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                value = f.get_tensor(key)
                name = key.removesuffix(".weight")
                if key.endswith(".weight") and name in selected:
                    entry = selected[name]
                    if Path(entry["file"]).name != entry["file"]:
                        raise ValueError("Expected a projection filename inside the bundle")
                    parts = _gptq_tensors(bundle / entry["file"], value, entry, group)
                    tensors.update({f"{name}.{suffix}": item for suffix, item in parts.items()})
                    converted.add(name)
                    members[name] = entry
                else:
                    tensors[key] = value
        if index.keys() & tensors.keys():
            raise ValueError("A tensor key occurs in more than one source shard")
        save_file(tensors, directory / shard, metadata={"format": "pt"})
        index.update(dict.fromkeys(tensors, shard))
        total_bytes += sum(t.numel() * t.element_size() for t in tensors.values())
        del tensors
        _verify_gptq_shard(directory / shard, members, bundle, group)
    if converted != expected:
        raise ValueError(f"Source checkpoint is missing {sorted(expected - converted)}")
    if original_index.exists():
        _write_json(directory / original_index.name, {"metadata": {"total_size": total_bytes}, "weight_map": index})
    for pattern in ("tokeniz*", "special_tokens_map.json", "added_tokens.json", "merges.txt",
                    "vocab.*", "generation_config.json", "chat_template*", "LICENSE*", "NOTICE*"):
        for file in source.glob(pattern):
            if file.is_file():
                shutil.copyfile(file, directory / file.name)
            elif file.name == "chat_templates" and file.is_dir():
                shutil.copytree(file, directory / file.name)
    config["quantization_config"] = {"quant_method": "gptq", "checkpoint_format": "gptq",
                                    "bits": 4, "group_size": group, "desc_act": False,
                                    "sym": True, "lm_head": False}
    _write_json(directory / "config.json", config)
    _write_json(directory / "ptqr-report.json",
                {"target": target, "layout": "gptq-v1", "runtime_validation": "pending", **record,
                 "projections": {n: {k: v for k, v in e.items() if k != "file"} for n, e in selected.items()}})
