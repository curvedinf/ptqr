# PTQR

PTQR fits a low-bit checkpoint to the outputs of a frozen teacher. Each source weight can round up or down on a learned group scale. The fitter checks every exported integer against those two choices using the scale as stored in the artifact.

The first comparison uses Inkling-2-Mini. Its public collection contains pinned copies of the native release, the historical PTQR checkpoint, and twelve comparison releases. The experiment registry identifies the target files inside each release. The initial code and engine exports await execution and validation. [Paper](paper/README.md) · [Experiments and checkpoints](experiments/README.md) · [Hugging Face collection](https://huggingface.co/collections/voodooquant/ptqr-evaluations-inkling-2-mini-6b148b5a1921e6cad75e3aa0)

## Quantize a dense decoder

Install from the checkout with Python 3.10 or newer. The `models` extra adds Transformers and Hub access.

```sh
python -m pip install -e '.[models]'
```

Prepare a JSONL file with one document per line. Assign training and validation documents before tokenization. These short records illustrate the file format.

```jsonl
{"split":"train","text":"A step-down transformer reduces alternating voltage."}
{"split":"validation","text":"Snow insulates the soil because it traps air."}
```

Point the command at a local floating-point Llama, Mistral, or Qwen2 decoder. For a Hub ID, add `--revision` to pin the input. This example fits the seven attention and MLP projections in each decoder block and writes a complete dense checkpoint in the GPTQ v1 layout.

```sh
ptqr quantize ./floating-decoder --data calibration.jsonl --target vllm --out ./decoder-ptqr
```

`--target sglang` uses the same dense checkpoint layout. The default `--target native` writes a matrix bundle with packed codes, FP16 scales, source tensor fingerprints, coverage and held-out projection errors. CPU is the default device. The dense path holds the teacher and sampled activations in memory. The fitter tiles output rows to limit optimizer memory. Engine fidelity and memory requirements are open measurements.

## Adapt a model

A model adapter yields a projection name, a frozen matrix in `[output, input]` order, and separate training and validation matrices in `[tokens, input]` order. A fit recipe can map those tensors from existing safetensors files. A fused expert can use an explicit expert index. Top-k routing IDs can select the rows that actually reached that expert. Capture inputs after gating for a down projection and pool all visits to a shared layer.

```sh
ptqr fit experiments/inkling-expert.example.json --out ./expert-fit
```

The example names a real expert in the public Inkling release. It needs a local copy of the declared weight shard, split calibration files, and a Transformers build containing the native Inkling expert converter. It produces a single expert projection. The [adapter reference](docs/adapters.md) describes the input contract and export coverage.

For an existing dense native bundle, the export step reads back its packed codes and checks the stored scales against the source weights before writing the engine checkpoint.

```sh
ptqr export ./dense-fit --source ./floating-decoder --target sglang --out ./dense-gptq
```

## Where the trainer came from

The original MI100 recipes supplied projection reconstruction, activation-weighted scale search, calibration sampling, and annealed rounding noise. The strict fitter keeps its source weights frozen throughout. The released Inkling trainer learned per-weight offsets as well as scales. The paper tracks the two methods independently. [Historical Inkling fitter](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/scripts/ptqr_inkling2.py) · [License](LICENSE) · [Attribution](NOTICE)
