# Fit one Inkling-2-Mini expert

The example fits the interleaved gate and up projection of expert 0 in physical layer 0 of Inkling-2-Mini. Inkling routes each token to a subset of its experts, so the fitter needs the inputs that actually reached this one. It writes a native INT4 projection bundle. If you want to evaluate a complete checkpoint, the registry already contains the published targets. [Example recipe](../experiments/inkling-expert.example.json) · [Complete checkpoints](../experiments/README.md)

## Prepare the source and captures

Use Python 3.10 or newer and a Transformers build with the Inkling expert converter. From the PTQR checkout, install the package in your training environment. The following Transformers revision contains the converter used by the reader. [Inkling dequantization implementation](https://github.com/huggingface/transformers/blob/2f1bc5e321b9a736200a590d6e7743ccdeb60772/src/transformers/core_model_loading.py#L772)

```sh
python -m pip install -e '.[models]' 'transformers @ git+https://github.com/huggingface/transformers@2f1bc5e321b9a736200a590d6e7743ccdeb60772'
mkdir -p ../inkling-fit/inputs
cp experiments/inkling-expert.example.json ../inkling-fit/recipe.json
hf download thinkingmachines/Inkling-2-Mini model-00001-of-00001.safetensors \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --local-dir ../inkling-fit/inputs
```

Bring two sets of teacher activations from that same model revision, captured on disjoint documents. The training and validation files are local inputs. Both need floating rows named `layer0.moe_inputs` and an aligned integer top-k route table named `layer0.routes`. The recipe selects rows with a route to expert 0. At least one such row must be present in each split. [Pinned source release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)

If you used the original Inkling capture script, its `train/` and `eval/` directories already hold the two tensors together. Set `INKLING_CAPTURES` to the root of your own capture directory and convert those files into the recipe’s format. [Original capture script](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/scripts/calibrate_inkling2.py#L128)

```sh
python - <<'PY'
import os
from pathlib import Path
import torch
from safetensors.torch import save_file

captures = Path(os.environ["INKLING_CAPTURES"])
inputs = Path("../inkling-fit/inputs")
for split, name in (("train", "train"), ("eval", "validation")):
    path = captures / split / "model.language_model.layers.0.mlp.experts.pt"
    rows, routes = torch.load(path, map_location="cpu", weights_only=True)
    save_file({"layer0.moe_inputs": rows.contiguous(),
               "layer0.routes": routes.long().contiguous()},
              inputs / f"{name}.safetensors")
PY
```

## Fit and read the result

The recipe uses four-bit weights, groups of 128 input channels and simulated groupwise INT8 inputs for the student. It requests an ActGRA basis of rank 16 for tiles of 64 output rows and refreshes the basis every eight updates. This is an initial setting for the comparison. The output directory must be new. CPU is the default device.

```sh
ptqr fit ../inkling-fit/recipe.json --out ../inkling-fit/expert0
```

In `expert0/ptqr.json`, look up `projections["model.llm.layers.0.mlp.experts.w13.expert0"]`. Compare `rtn_mse` and `fit_mse` on its `validation_rows`. A lower value means the projection outputs were closer to the original expert on those held-out rows.

To compare the training memory, copy the recipe alongside the original and change only `"optimizer": "actgra"` to `"optimizer": "adam"`. Run it in a fresh process on the same device with a new output directory. Compare held-out error in `ptqr.json` alongside wall time, peak process RSS and, on CUDA or ROCm, peak allocated and reserved bytes in each run’s `resources.json`. [Fit settings](adapters.md#fit-settings) · [Study protocol](../paper/README.md)
