# Model and export adapters

Use a matrix adapter when a checkpoint stores fused experts, revisits a layer, or keeps weights in a model-specific format. The fitting code needs the decoded weights and the inputs that reached each projection. An export adapter handles how an engine stores those results. The first-fit guide walks through a routed projection using Inkling-2-Mini. [Inkling example](first-fit.md)

## Supplying a projection

`fit_matrix(weight, training, validation, FitConfig(...))` accepts a floating weight matrix shaped `[output, input]` and two activation matrices shaped `[tokens, input]`. Row order defines output order. Columns form contiguous quantization groups. Supply the same column order in both splits. For an expert's down projection, capture inputs after gating. For a shared layer, sample all visits.

| Input form | Recipe fields | Meaning |
| --- | --- | --- |
| Dense safetensors | `file`, `key` | A two-dimensional tensor |
| Floating fused expert | `file`, `key`, `expert_index` | Slice axis zero of a three-dimensional weight tensor |
| Native Inkling expert | Same fields plus `"layout":"inkling-native-expert"` | Read one expert and its associated format-specific scales from the shard, then call the Transformers Inkling converter |
| Routed inputs | `file`, `key`, `routes_key`, `routed_expert` | Keep rows with that expert ID in the aligned integer top-k table |

The Inkling example selects expert 0 in layer 0. The recipe names the native weight shard and the two safetensors files containing captured inputs and routes. Supply those three files at the paths relative to the recipe and use a Transformers build containing `Inkling2LoopDequantizeExperts`. The command writes that expert’s gate/up projection to a native bundle. [Example recipe](../experiments/inkling-expert.example.json)

```sh
ptqr fit experiments/inkling-expert.example.json --out inkling-expert-fit
```

A recipe can name several projections. Each needs a unique name. A Python adapter can also yield `Projection` instances directly to `write_bundle` and map the fitted tensors back to the model’s fused names and row order. [Adapter implementation](../src/ptqr/adapters.py)

## Fit settings

The four modes let you measure the effect of learning the scale, the rounding decision, or both on the same captured inputs.

| Setting | Available choices |
| --- | --- |
| `mode` | `rtn` fixes scales and rounds to nearest. `scales` trains scales with nearest rounding. `rounding` trains rounding on fixed scales. `strict` trains both. |
| `scale_init` | `absmax` covers the signed range. `activation-mse` uses the training inputs' second moments to search candidate scales before fitting. |
| `bits` | 4 uses codes −8 through 7. 8 uses −127 through 127. Both store FP16 scales. |
| `activation` | `float` retains floating inputs in the objective. `int8-group` simulates per-token, per-group symmetric INT8 inputs for the student. |
| `optimizer` | `adam` (default) keeps a separate first and second moment for each trainable rounding score. `actgra` fits a basis to training inputs and updates rounding scores along those directions. It applies in `strict` and `rounding` modes. Both use ordinary Adam for trainable scales. |
| `actgra_rank`, `actgra_refresh` | Maximum basis rank and number of updates between basis fits. Defaults are 128 and 8. The fitter caps the rank at the tile’s output rows, input width and available training rows. The Inkling example requests rank 16 for tiles of 64 output rows. |
| `dither` | Initial width of uniform noise around a rounding decision. The schedule turns off the noise for the final phase. Zero disables rounding noise throughout. The seed still controls minibatch sampling. |
| `group_size`, `tile_rows`, `batch_rows`, `steps`, `seed` | Control group width, working memory, optimization and repeatability. Input width must be a multiple of group size. |

The reconstruction target is the source projection applied to the supplied teacher inputs. The fitter records held-out mean square error for the candidate and full-range nearest rounding, plus mean squared teacher output. Dataset-level logit KL, task scores and retention require separate evaluation. [Fit implementation](../src/ptqr/fit.py)

For a tile with `h` output rows, `w` input channels and rank `r`, ActGRA keeps a BF16 first moment with `h × r` entries and one FP32 variance per output row. Its FP32 activation basis has `w × r` entries. The rounding scores still span the whole tile, and fitting the basis takes temporary memory and compute. Peak memory for an Inkling fit remains unmeasured. [PTQR implementation](../src/ptqr/actgra.py) · [Original PocketRL method](https://github.com/dualverse-ai/pocketrl/blob/82ffdcc5b8bc4f02975c4c824c2bd1ea92448a09/README.md#how-it-works)

Each command writes `resources.json` with end-to-end wall seconds, including model resolution for a Hub input. On Linux and macOS the host figure is the process-lifetime RSS high-water mark. For an explicitly selected CUDA or ROCm device, the two accelerator figures are PyTorch allocator peaks for allocated and reserved bytes. Whole-device and multi-process peaks need separate instrumentation.

## Export coverage

Choose the native format to inspect a fit or keep a partial model. For a full dense checkpoint, the vLLM and SGLang export targets both write GPTQ v1. The source implements the writers. Numerical checks in each engine remain pending.

| Representation | Scope of the initial writer | Evidence level |
| --- | --- | --- |
| Native matrix bundle | Signed INT4 or INT8, group scales, optional INT8 activation simulation, named projections and provenance | Source implementation |
| Dense GPTQ v1 for vLLM and SGLang | Floating-source Llama, Mistral or Qwen2 with all seven decoder projections, INT4, group 32/64/128, floating activations. Embedding, head, bias and normalization tensors are copied from the source. | Writer implemented. Engine loading and logits pending. |
| Inkling full-model checkpoint | Individual native experts can feed the fitter. A full writer must reassemble expert rows, preserve shared blocks and carry vision and drafter assets. | End-to-end integration pending |

In the dense format, eight unsigned four-bit lanes occupy each INT32 word along the input axis. Signed codes are biased by eight. The GPTQ v1 zero field stores seven for that bias. Per-group scales are indexed by input group and output row. The model configuration advertises the GPTQ packing and the PTQR report identifies the fitting algorithm. [Export code](../src/ptqr/artifacts.py) · [vLLM GPTQ implementation](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization) · [SGLang GPTQ implementation](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/quantization/gptq)

To export an existing dense bundle, pass the local copy of the same floating checkpoint used for the fit. The writer takes the unquantized tensors and tokenizer from that directory and reads back the packed integers before publishing the output directory.

```sh
ptqr export ./dense-fit --source ./original-decoder --target sglang --out ./dense-gptq
```
