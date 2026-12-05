# PTQR

PTQR is a PyTorch toolkit for fitting 4-bit and 8-bit weights to a frozen model’s outputs. It learns group scales and rounding decisions from calibration inputs. Its report shows whether those choices reproduce held-out layer outputs more closely than ordinary nearest rounding.

**[Compare the 14 Inkling-2-Mini checkpoint releases](experiments/README.md)**

![For a source weight of 5, scale 2 gives values 4 and 6 (codes 2 and 3). Scale 0.75 gives values 4.5 and 5.25 (codes 6 and 7).](docs/rounding-grid.svg)

The integer can move several codes as its group scale changes. At the final scale it must be one of the two codes bracketing the original weight, clipped to the range the format can store. The exporter checks this rule after reading the packed codes and scales back from disk. [Method and evaluation protocol](paper/README.md)

## What has been measured?

On a Qwen3.8-27B INT8 probe, median KL divergence from the reference was **0.0110 for one-shot GPTQ and 0.00694 for an earlier PTQR trainer**. Greedy agreement with the reference rose from 38 to 42 of 52 cases. That trainer updated weights at fixed scales. The strict fitter above still awaits independent quality measurements and engine validation. [Original experiment record](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/docs/recipes/surface_experiments_ledger.jsonl#L60)

For Inkling, the collection includes the native release, historical W4A8 PTQR, expert-only INT4 alternatives, and llama.cpp variants at comparable file sizes. Each entry identifies the publisher, weight files, tensor coverage and available build-cost evidence. [Checkpoint collection](https://huggingface.co/collections/voodooquant/ptqr-evaluations-inkling-2-mini-6b148b5a1921e6cad75e3aa0)

## Fit a model

The first-fit guide uses a pinned 135M-parameter decoder and a small calibration file included in this repository. It takes you from installation to the two error values to inspect for a projection. Python 3.10 or newer is required. CPU is the default. [Fit your first model](docs/first-fit.md)

For a new architecture or a vLLM or SGLang checkpoint export, the adapter reference describes the tensor inputs, supported layouts and required files. [Model and export adapters](docs/adapters.md) · [Apache 2.0 license](LICENSE) · [Attribution](NOTICE)
