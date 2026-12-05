# Fit an INT4 checkpoint

Use the public SmolLM2-135M decoder to see how PTQR compares learned rounding with nearest rounding. The source checkpoint has one 269 MB weight shard. This example fits the attention and MLP projections on CPU and writes a native matrix bundle. Its four short calibration documents illustrate the workflow. The Inkling study uses its own teacher and evaluation protocol. [Pinned SmolLM2 files](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [Example calibration documents](examples/calibration.jsonl)

## Install PTQR

From a shell with Git and Python 3.10 or newer, clone the project and install its model-loading dependencies into a virtual environment.

```sh
git clone https://github.com/curvedinf/ptqr.git
cd ptqr
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[models]'
```

## Fit the projections

The model’s hidden width is 576, which divides into groups of 64. The command pins the source revision, samples up to 16 activation rows per projection per split, and takes two optimizer steps per output-row tile. The output directory must be new. [Model configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json)

```sh
ptqr quantize HuggingFaceTB/SmolLM2-135M \
  --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
  --data docs/examples/calibration.jsonl --group-size 64 \
  --capture-rows 16 --steps 2 --out smollm2-ptqr
```

## Read the comparison

Open `smollm2-ptqr/ptqr.json`. Each projection has an error for the two methods on the same held-out inputs. This command reads the first layer’s attention query projection.

```sh
python - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("smollm2-ptqr/ptqr.json").read_text())
query = report["projections"]["model.layers.0.self_attn.q_proj"]
for field in ("validation_rows", "rtn_mse", "fit_mse"):
    print(field, query[field])
PY
```

`rtn_mse` is the mean squared output error for nearest rounding. `fit_mse` is the error for the learned fit. A smaller value means closer agreement with the original projection on those rows. The result for a single projection leaves whole-model quality open. `resources.json` records wall time and available memory measurements.

For your own fit, put representative documents in JSONL with a `text` field and a `split` of `train` or `validation`. Keep documents disjoint across splits. The dense adapter accepts floating Llama, Mistral and Qwen2 checkpoints. [Adapter reference](adapters.md)
