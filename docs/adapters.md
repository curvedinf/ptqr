# Model and export adapters

## Supplying a projection

`fit_matrix(weight, training, validation, FitConfig(...))` accepts floating PyTorch tensors. Row order in the weight matrix defines output order. Input columns form contiguous groups. Preserve the source group axis and use the same coordinate system for both calibration splits. Each adapter supplies the inputs at the projection itself, including any upstream normalization, permutation, gating, or routing.

| Input form | Recipe fields | Meaning |
| --- | --- | --- |
| Dense safetensors | `file`, `key` | A two-dimensional tensor |
| Floating fused expert | `file`, `key`, `expert_index` | Slice axis zero of a three-dimensional weight tensor |
| Native Inkling expert | Same fields plus `"layout":"inkling-native-expert"` | Read one expert and its associated format-specific scales from the shard, then call the Transformers Inkling converter |
| Routed inputs | `file`, `key`, `routes_key`, `routed_expert` | Keep rows with that expert ID in the aligned integer top-k table |

Paths are relative to the recipe. A recipe can contain many projections. Every name must be unique. A new architecture can instead yield `Projection` instances directly to `write_bundle`. This also supports other source formats whose decoded weights and post-routing inputs are available in Python. The adapter owns the mapping back to fused model names and row order. [Model adapters](../src/ptqr/adapters.py) · [Example recipe](../experiments/inkling-expert.example.json)

## Fit settings

| Setting | Available choices |
| --- | --- |
| `mode` | `rtn` fixes scales and rounds to nearest. `scales` trains scales with nearest rounding. `rounding` trains rounding on fixed scales. `strict` trains both. |
| `scale_init` | `absmax` covers the signed range. `activation-mse` uses the training inputs' second moments to search candidate scales before fitting. |
| `bits` | 4 uses codes −8 through 7. 8 uses −127 through 127. Both store FP16 scales. |
| `activation` | `float` retains floating inputs in the objective. `int8-group` simulates per-token, per-group symmetric INT8 inputs for the student. |
| `dither` | Initial width of uniform noise around a rounding decision. The geometric schedule reaches a deterministic final phase. Zero selects deterministic training. |
| `group_size`, `tile_rows`, `batch_rows`, `steps`, `seed` | Control group width, working memory, optimization and repeatability. Input width must divide evenly into groups. |

The reconstruction target is the source projection applied to the supplied teacher inputs. The fitter records held-out mean square error for the candidate and full-range nearest rounding, plus mean squared teacher output. Dataset-level logit KL, task scores and retention require separate evaluation. [Fit implementation](../src/ptqr/fit.py)

Each command writes `resources.json` with end-to-end wall seconds, including model resolution for a Hub input. On Linux and macOS the host figure is the process-lifetime RSS high-water mark. For an explicitly selected CUDA or ROCm device, the two accelerator figures are PyTorch allocator peaks for allocated and reserved bytes. Whole-device and multi-process peaks need separate instrumentation.

## Export coverage

| Representation | Scope of the initial writer | Evidence level |
| --- | --- | --- |
| Native matrix bundle | Signed INT4 or INT8, group scales, optional INT8 activation simulation, named projections and provenance | Source implementation |
| Dense GPTQ v1 for vLLM and SGLang | Floating-source Llama, Mistral or Qwen2 with all seven decoder projections, INT4, group 32/64/128, floating activations. Embedding, head, bias and normalization tensors are copied from the source. | Writer implemented. Engine loading and logits pending. |
| Inkling full-model checkpoint | Individual native experts can feed the fitter. A full writer must reassemble expert rows, preserve shared blocks and carry vision and drafter assets. | End-to-end integration pending |

In the dense format, eight unsigned four-bit lanes occupy each INT32 word along the input axis. Signed codes are biased by eight. The GPTQ v1 zero field stores seven for that bias. Per-group scales are indexed by input group and output row. The model configuration advertises the GPTQ packing and the PTQR report identifies the fitting algorithm. [Export code](../src/ptqr/artifacts.py) · [vLLM GPTQ implementation](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization) · [SGLang GPTQ implementation](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/quantization/gptq)
