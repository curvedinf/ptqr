# Learning rounding and group scales for post-training quantization

**Working paper · experimental protocol and published evidence · December 2026**

## Abstract

Two decisions determine a weight in a groupwise integer checkpoint. The scale sets the grid, and rounding chooses a grid point. PTQR fits both to projection outputs while freezing the source weights. At the final stored scale, each integer must be a clipped floor or ceiling of its source weight divided by that scale. We propose to measure the contribution of each decision on Inkling-2-Mini and compare the resulting quality and build cost with released one-shot, learned and mixed-format checkpoints. The registry pins fourteen releases. Common-protocol quality scores, build-memory measurements and engine validation remain open. [Checkpoint registry](../experiments/inkling-2-mini.json)

## Method

Let $w_i$ be the frozen source weight, $s_g>0$ the serialized scale of its input-channel group, and $C$ clipping to the representable integer interval. The strict export permits

$$
q_i \in \{C(\lfloor w_i/s_g\rfloor),\ C(\lceil w_i/s_g\rceil)\}, \qquad \widehat w_i=s_g q_i .
$$

For signed INT4 the interval is $[-8,7]$. At a fixed scale the two integers differ by at most one. An exact grid point has one legal value. Saturated weights can also have only one choice, and their distance from the source can exceed one scale step. When scales train, the legal pair can move relative to the initial grid. For example, $w=0.92$ gives codes 4 and 5 at $s=0.20$, and codes 6 and 7 at $s=0.15$. Both exports meet the same bound. The rounding constraint alone supplies no bound of one integer relative to initialization and no guarantee of retaining a downstream capability.

For input rows $X$ sampled from the teacher, each projection minimizes reconstruction error between $XW^T$ and $A(X)\widehat W^T$. The activation function $A$ either preserves floating inputs or simulates symmetric groupwise INT8 for the student. The strict fit learns log-scale offsets and a binary rounding decision per weight with a straight-through gradient. Annealed uniform noise explores the two choices during training. Export makes a deterministic choice and checks it using the stored FP16 scale. The implementation tiles output rows and records held-out reconstruction error. [Fitter](../src/ptqr/fit.py)

AdaRound established the use of reconstruction data to choose up or down rounding. PTQR combines a moving group grid, a final-scale constraint and an optional quantized activation model. A direct AdaRound baseline and ablations for scales, rounding, scale initialization and dither are necessary to attribute any difference. The historical Inkling trainer instead learned floating per-weight offsets. Its released checkpoint supplies an empirical comparison with the earlier method. [AdaRound paper](https://proceedings.mlr.press/v119/nagel20a.html) · [Historical fitter](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/scripts/ptqr_inkling2.py)

## Reference and comparisons

The teacher is Thinking Machines Lab’s **released** Inkling-2-Mini. Routed experts in physical layers 0–19 use NVFP4 and those in layers 20–23 use MXFP8. Decoding those tensors yields a reference for preserving the public release. The middle twelve layers are visited three times. Calibration must sample repeated visits, keep tokens aligned with their expert routes, and keep held-out documents disjoint. The pretrained BF16 values preceding the public expert quantization are unavailable in this reference. [Pinned release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [Historical calibration implementation](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/scripts/calibrate_inkling2.py)

The checkpoint comparison asks what quality each released artifact provides at its on-disk size. The controlled comparison asks what the fitting algorithm contributes when the teacher, tensor coverage, activation precision, group size, calibration data and evaluation inputs match. Report dense INT4, floating four-bit, nonlinear/codebook and mixed GGUF results with their actual representations. GGUF runs in llama.cpp and ik_llama.cpp get their own runtime rows. [Experiment design and comparison methods](../experiments/README.md)

## Evidence available before a common evaluation

| Source and conditions | Reported observation | What it can establish |
| --- | --- | --- |
| Historical Qwen3.8-27B INT8, frozen-scale weight-updating variant, 52 greedy probes | Median logit KL was 0.0110 for deployed one-shot GPTQ and 0.00694 after the fit. Greedy agreement rose from 38/52 to 42/52. | Matched historical fidelity evidence on that model and probe. [Experiment record](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/docs/recipes/surface_experiments_ledger.jsonl#L60) |
| Ar4ikov Inkling experts-only AWQ, WikiText-2, 32,736 tokens and 1,024-token windows | Publisher reports perplexity 7.441 for the reference and 7.496 for AWQ. | A reported within-publisher comparison for one text metric. [Pinned card](https://huggingface.co/Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4/blob/cefb5471184f37ce459877174e234b651f1d4773/README.md) |

The retention hypothesis is that a frozen source with limited rounding freedom can reduce regressions relative to wider weight updates at matched precision and budget. Evaluate that hypothesis on held-out capability tasks and inspect individual regressions. A projection-error average or a short greedy probe cannot establish resistance to catastrophic forgetting.

## Measurements and interpretation

1. **Fidelity.** Align tokenizer revision, chat template and positions. Compute teacher-to-student logit KL, mean negative log-likelihood, perplexity and greedy top-1 agreement on disjoint documents. Publish the averaging rule, token count, document count and confidence intervals resampled by document.
2. **Capabilities.** Score reasoning, code, multilingual, tool-use and visual tasks separately. Retain per-task denominators, reference scores and paired differences. Mark vision coverage and evaluation eligibility for each artifact.
3. **Resource cost.** Record target, auxiliary vision and drafter bytes separately. For builds, report calibration examples and tokens, device type and count, wall time, accelerator-hours, peak memory per accelerator, and peak host RAM. Tag estimates and publisher reports. Keep runtime memory under fixed context and batch conditions in its own column.
4. **Runtime fidelity.** Read back packed integers and scales, then compare fixed layer outputs and logits from each engine against the reference arithmetic. Record runtime, revision and hardware per component. Disclose any precision conversion required by the runtime.

## Status

The public registry records published artifact identity and file sizes. The figures above come from their linked sources. The new strict fitter, its engine loaders, the retention hypothesis and the common Inkling comparison have no measured results in this draft. [Experiments](../experiments/README.md)
