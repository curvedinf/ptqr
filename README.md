# PTQR

Four-bit weights leave more GPU memory for long contexts, but rounding the weights can change a model’s answers. PTQR is a PyTorch toolkit for people building or choosing quantized checkpoints. It grew out of work on an Inkling-2-Mini checkpoint for four AMD MI100 GPUs. The question behind it is whether a short training pass can recover quality at the same bit width, and how much memory and compute that pass costs. [Original Inkling checkpoint](https://huggingface.co/voodooquant/Inkling-2-Mini-INT4-PTQR/blob/3f17a357341a5fa74c4abe2acae4b490d1ba52f3/README.md)

PTQR stands for *post-training quantization with rounding-dither retraining*. A layer sums many weights’ contributions. Even when each weight is rounded to its nearest value, their errors can add in the same direction. PTQR uses inputs from the original model to learn which weights should round up or down together. It compares the fitted layer with nearest rounding on held-out inputs.

The strict trainer freezes the original weights and learns a scale for each group. We limit each weight’s rounding choice because calibration covers only a fraction of what a pretrained model learned. A fit that improves on those examples could still lose a capability they never exercise. Whether bounded rounding helps guard against that kind of forgetting is one of the questions in the paper. [Method and evaluation protocol](paper/README.md)

**[Compare the 14 Inkling-2-Mini checkpoint releases](experiments/README.md)**

## What the rounding limit means

At the final stored scale, each weight may use the integer just below or just above its original value divided by that scale, clipped to the format’s range. The two choices differ by at most one code. Training the scale can move the pair. The exporter reads the codes and scales back from disk and checks the bound for every fitted weight.

![For a source weight of 5, scale 2 gives values 4 and 6 (codes 2 and 3). Scale 0.75 gives values 4.5 and 5.25 (codes 6 and 7).](docs/rounding-grid.svg)

## Why compare Inkling-2-Mini checkpoints?

Inkling already has several four-bit releases built from the same public model. The RTN, GPTQ and AWQ checkpoints in this study occupy 16.47–16.61 GB and quantize the routed experts. The historical PTQR target occupies 14.94 GB and also quantizes language projections and the vision encoder. Those differences matter when choosing what to download. To isolate what the fitting method contributes, the paper calls for matching tensor coverage, activation precision and calibration data. It also tracks peak build memory and accelerator-hours wherever they are reported. [Checkpoint inventory](experiments/README.md) · [Evaluation copies on Hugging Face](https://huggingface.co/collections/voodooquant/ptqr-evaluations-inkling-2-mini-6b148b5a1921e6cad75e3aa0)

On 12 held-out Inkling images, the historical INT8 vision fit reduced relative mean squared projection error from **0.0000951 to 0.0000920** against the original vision encoder. That result covers the earlier trainer and the vision projections. The strict INT4 language comparison is pending. [Inkling vision experiment record](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/docs/recipes/surface_experiments_ledger.jsonl#L916)

## Fit an Inkling projection

The first-fit guide uses the published Inkling-2-Mini weights and activations routed to one expert. Its ActGRA option uses directions learned from those activations to keep a smaller optimizer state for rounding. The guide shows how to compare it with ordinary Adam on the same inputs and where to find held-out error and peak memory. [Fit one Inkling expert](docs/first-fit.md) · [Model adapters and vLLM/SGLang export coverage](docs/adapters.md) · [License](LICENSE)
