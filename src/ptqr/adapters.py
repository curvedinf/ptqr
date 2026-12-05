"""Model adapters supply frozen matrices and the inputs that reached them."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import Tensor, nn

from .fit import FitConfig


DECODER_SUFFIXES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


@dataclass
class Projection:
    name: str
    weight: Tensor
    training: Tensor
    validation: Tensor


def _read(root, spec):
    with safe_open(root / spec["file"], framework="pt", device="cpu") as f:
        key = spec["key"]
        if "expert_index" in spec:
            expert = spec["expert_index"]
            view = f.get_slice(key)
            shape = view.get_shape()
            if len(shape) != 3 or not 0 <= expert < shape[0]:
                raise ValueError(f"Expected an expert index into [experts, out, in] for {key}")
            return view[expert]
        rows = f.get_tensor(key)
        if "routes_key" in spec:
            routes = f.get_tensor(spec["routes_key"])
            expert = spec["routed_expert"]
            if (expert < 0 or routes.ndim != 2 or routes.shape[0] != rows.shape[0]
                    or routes.dtype not in (torch.int16, torch.int32, torch.int64)):
                raise ValueError("Expected integer top-k route IDs aligned with the input rows")
            rows = rows[(routes == expert).any(-1)]
        return rows


def _inkling_expert(root, spec):
    """Decode one expert with the Transformers conversion used by the original recipe."""
    try:
        from transformers.core_model_loading import Inkling2LoopDequantizeExperts
    except ImportError as exc:
        raise ImportError("Install a Transformers build with Inkling2LoopDequantizeExperts") from exc
    key, expert = spec["key"], spec["expert_index"]
    fields = [key + tail for tail in ("", "_scale", "_amax", "_outer_scale_denominator")]
    tensors = {}
    with safe_open(root / spec["file"], framework="pt", device="cpu") as f:
        for name in fields:
            if name not in f.keys():
                continue
            if name.endswith("_denominator"):
                tensors[name] = f.get_tensor(name)
            else:
                view = f.get_slice(name)
                if not 0 <= expert < view.get_shape()[0]:
                    raise ValueError(f"Expert {expert} out of range for {name}")
                tensors[name] = view[expert:expert + 1]
    if key not in tensors or key + "_scale" not in tensors:
        raise ValueError(f"Missing packed weights or scale for {key}")
    return Inkling2LoopDequantizeExperts().convert(tensors, fields, ["weight"])["weight"][0]


def from_recipe(path: Path):
    recipe = json.loads(path.read_text())
    if recipe.get("schema") != 1 or not recipe.get("source") or not recipe.get("projections"):
        raise ValueError("A schema-1 recipe needs source provenance and at least one projection")
    config = FitConfig(**recipe.get("fit", {}))

    def projections():
        for entry in recipe["projections"]:
            weight = entry["weight"]
            layout = weight.get("layout", "matrix")
            if layout not in ("matrix", "inkling-native-expert"):
                raise ValueError(f"Unknown source layout {layout!r}")
            read_weight = _inkling_expert if layout == "inkling-native-expert" else _read
            if entry["train"] == entry["validation"]:
                raise ValueError("Provide separate training and validation inputs")
            yield Projection(entry["name"], read_weight(path.parent, weight),
                             _read(path.parent, entry["train"]), _read(path.parent, entry["validation"]))

    return recipe["source"], config, projections()


class InputReservoir:
    """Uniform sample of token inputs across all calls to a projection, including repeated visits."""

    def __init__(self, limit, seed):
        self.limit = limit
        self.rng = torch.Generator().manual_seed(seed)
        self.keys = torch.empty(0, dtype=torch.float64)
        self.rows = None

    def observe(self, tensor):
        values = tensor.detach().reshape(-1, tensor.shape[-1])
        keys = torch.rand(len(values), generator=self.rng, dtype=torch.float64)
        all_keys = torch.cat((self.keys, keys))
        keep = all_keys.topk(min(len(all_keys), self.limit)).indices
        old = keep[keep < len(self.keys)]
        fresh = keep[keep >= len(self.keys)] - len(self.keys)
        rows = values.index_select(0, fresh.to(values.device)).cpu()
        if self.rows is not None:
            rows = torch.cat((self.rows[old], rows))
        self.keys = torch.cat((self.keys[old], keys[fresh]))
        self.rows = rows


def dense_snapshot(model_id, revision):
    directory = Path(model_id)
    if directory.is_dir():
        if revision:
            raise ValueError("Use a revision with a Hub model ID, or pass a pinned local directory")
        return directory, {"local_snapshot": directory.name}
    if not revision:
        raise ValueError("Pass --revision for a Hub model ID")
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().model_info(model_id, revision=revision).sha
    path = snapshot_download(model_id, revision=sha, allow_patterns=[
        "*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "*.tiktoken"
    ])
    return Path(path), {"model": model_id, "revision": sha}


def capture_dense(directory, data, config, *, limit, max_length, device):
    """Capture standard floating Llama, Mistral and Qwen2 decoder projections."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    spec = AutoConfig.from_pretrained(directory, local_files_only=True)
    if spec.model_type not in ("llama", "mistral", "qwen2") or getattr(spec, "quantization_config", None):
        raise ValueError("Use a matrix recipe for other architectures or prequantized source weights")
    if limit < 1 or max_length < 1:
        raise ValueError("capture rows and maximum sequence length must be positive")
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True,
                                                 torch_dtype="auto", use_safetensors=True)
    model.eval().requires_grad_(False).to(device)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    modules = {f"model.layers.{i}.{key}": layer.get_submodule(key)
               for i, layer in enumerate(model.model.layers) for key in DECODER_SUFFIXES}
    for name, module in modules.items():
        if not isinstance(module, nn.Linear) or module.in_features % config.group_size:
            raise ValueError(f"Unsupported dense projection {name}")
    if len({id(m.weight) for m in modules.values()}) != len(modules):
        raise ValueError("Tied projection weights require an adapter that combines all call sites")
    samples = {split: {name: InputReservoir(limit, config.seed + idx + offset)
                       for idx, name in enumerate(modules)}
               for offset, split in enumerate(("train", "validation"), start=1)}
    seen = {}
    handles = []
    split = None
    try:
        for name, module in modules.items():
            def observe(_module, args, *, key=name):
                samples[split][key].observe(args[0])
            handles.append(module.register_forward_pre_hook(observe))
        with data.open(encoding="utf-8") as stream, torch.inference_mode():
            for line in stream:
                if not line.strip():
                    continue
                item = json.loads(line)
                split, text = item["split"], item["text"]
                if split not in samples or not isinstance(text, str) or not text.strip():
                    raise ValueError("Each JSONL record needs train or validation and nonempty text")
                digest = hashlib.sha256(text.encode()).digest()
                if digest in seen:
                    if seen[digest] != split:
                        raise ValueError("The same document occurs in both calibration splits")
                    continue
                seen[digest] = split
                tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
                model.model(**tokens.to(device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    model.cpu()
    for name, module in modules.items():
        rows = [samples[s][name].rows for s in ("train", "validation")]
        if any(t is None or not len(t) for t in rows):
            raise ValueError(f"Missing calibration rows for {name}")
        yield Projection(name, module.weight.detach(), *rows)
