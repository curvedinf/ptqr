# Learning rounding and group scales for post-training quantization

**Working paper · experimental protocol and published evidence · December 2026**

## Abstract

How much of a model’s output can a four-bit checkpoint preserve if each weight may only round up or down? PTQR learns that decision and the scale shared by a group of weights. The source weights remain frozen. We propose two comparisons on Inkling-2-Mini. One holds tensor coverage, precision and calibration fixed to isolate the effect of learned rounding. The other compares the quality, size and build cost of checkpoints a user can already download. Fourteen releases are pinned for evaluation. Measurements of the strict fitter and its engine exports are pending. [Experiment inventory](../experiments/README.md)

## Method

Nearest rounding minimizes each weight’s error on a fixed grid. Projection outputs also depend on how those errors add together. Consider weights 0.375 and 0.375, input `[1, 1]`, and a scale of 1. The original output is 0.75. Nearest rounding gives 0. Rounding either weight up gives 1, reducing absolute output error from 0.75 to 0.25. Calibration provides the inputs on which the fitter makes that choice.

Let $w_i$ be the frozen source weight, $s_g>0$ the serialized scale of its input-channel group, and $C$ clipping to the representable integer interval. The strict export permits

$$
q_i \in \{C(\lfloor w_i/s_g\rfloor),\ C(\lceil w_i/s_g\rceil)\}, \qquad \widehat w_i=s_g q_i .
$$

For signed INT4 the interval is $[-8,7]$. At any one scale the permitted codes differ by at most one. An exact grid point has a single legal code. Clipping can also collapse the pair to one value, with reconstruction error greater than a scale step. Across two different scales the integer can move several codes. For $w=5$, a scale of 2 permits codes 2 and 3, while a scale of 0.75 permits codes 6 and 7. The bound is measured on the final stored grid. [Rounding diagram](../docs/rounding-grid.svg)

For input rows $X$ sampled from the original model, the objective compares the original projection $XW^T$ with the quantized projection $A(X)\widehat W^T$. Here $A(X)$ is either the floating input or a simulation of groupwise INT8 input quantization. The strict fit learns log-scale offsets and a binary rounding decision per weight with a straight-through gradient. Annealed uniform noise explores the two choices during training. Export makes a deterministic choice and checks it against the stored FP16 scale. The implementation fits tiles of output rows and records held-out mean squared error. [Fitter](../src/ptqr/fit.py)

AdaRound established the use of reconstruction data to choose up or down rounding. PTQR combines a moving group grid, a final-scale constraint and an optional quantized activation model. A direct AdaRound baseline and ablations for scales, rounding, scale initialization and dither are necessary to attribute any difference. The historical Inkling trainer instead learned floating per-weight offsets. Its released checkpoint supplies an empirical comparison with the earlier method. [AdaRound paper](https://proceedings.mlr.press/v119/nagel20a.html) · [Historical fitter](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/scripts/ptqr_inkling2.py)

We also propose a matched comparison of ordinary Adam and an adaptation of PocketRL’s ActGRA. PTQR fits a low-rank basis to the student’s training inputs and projects the gradient of each rounding score into that basis. Group scales still use ordinary Adam. Both fits use the same source, captures, seed, tile size and number of steps. The comparison will report peak host and accelerator memory, wall time and held-out reconstruction error. We have no measurements for either arm of this experiment. [PocketRL algorithm](https://github.com/dualverse-ai/pocketrl/blob/82ffdcc5b8bc4f02975c4c824c2bd1ea92448a09/pocketrl/actgra.py) · [Inkling fit settings](../experiments/inkling-expert.example.json)

## Reference and comparisons

The teacher is Thinking Machines Lab’s **released** Inkling-2-Mini. Routed experts in physical layers 0–19 use NVFP4 and those in layers 20–23 use MXFP8. Decoding those tensors yields a reference for preserving the public release. The middle twelve layers are visited three times. Calibration must sample repeated visits, keep tokens aligned with their expert routes, and keep held-out documents disjoint. The pretrained BF16 values preceding the public expert quantization are unavailable in this reference. [Pinned release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [Historical calibration implementation](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/scripts/calibrate_inkling2.py)

The checkpoint comparison asks what quality each released artifact provides at its on-disk size. The controlled comparison asks what the fitting algorithm contributes when the teacher, tensor coverage, activation precision, group size, calibration data and evaluation inputs match. Report dense INT4, floating four-bit, nonlinear/codebook and mixed GGUF results with their actual representations. GGUF runs in llama.cpp and ik_llama.cpp get their own runtime rows. [Experiment design and comparison methods](../experiments/README.md)

MACaQ gives us a second way to study how revisiting a rounding decision changes quality. Each scalar flip moves to a neighbor of the *current* FP4 code and a weight can move again on a later iteration. Strict PTQR restricts the final integer code to the two neighbors of the *source* weight at the stored scale. On Inkling’s routed experts we will pair each method with its own rounding baseline, holding the representation and activation path fixed within each pair. Across formats we will compare held-out quality, total bytes and build cost. The study also includes the paper’s seven MXFP4 configurations and its weight-only IQ3_S and IQ3_XXS codebook refinements. [MACaQ Flip-Refinement](https://arxiv.org/html/2611.10649v2#Sx2.SSx5) · [Inkling comparison and published resource measurements](../experiments/macaq.md)

## Evidence available before a common evaluation

Two Inkling measurements establish the kind of fidelity each publisher evaluated. One measures a historical INT8 vision fit and the other measures a four-bit language quantization. Each uses its own reference, metric and held-out data.

| Source and conditions | Reported observation | What it can establish |
| --- | --- | --- |
| Historical Inkling-2-Mini INT8 vision fit, 48 training images and 12 held-out images | Relative mean squared error against the BF16 vision projection outputs was 0.0000951 with nearest rounding and 0.0000920 after fitting. | Within-encoder reconstruction evidence for the historical trainer. [Experiment record](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/docs/recipes/surface_experiments_ledger.jsonl#L916) |
| Ar4ikov Inkling experts-only AWQ, WikiText-2, 32,736 tokens and 1,024-token windows | Publisher reports perplexity 7.441 for the reference and 7.496 for AWQ. | A reported within-publisher comparison for one text metric. [Pinned card](https://huggingface.co/Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4/blob/cefb5471184f37ce459877174e234b651f1d4773/README.md) |

The retention hypothesis is that a frozen source with limited rounding freedom can reduce regressions relative to wider weight updates at matched precision and budget. Evaluate that hypothesis on held-out capability tasks and inspect individual regressions. A projection-error average or a short greedy probe cannot establish resistance to catastrophic forgetting.

## Measurements and interpretation

The primary fidelity comparison uses identical inputs for the original model and each candidate. Capability scores and build costs answer separate questions for readers choosing a checkpoint.

1. **Fidelity.** Align tokenizer revision, chat template and positions. Compute teacher-to-student logit KL, mean negative log-likelihood, perplexity and greedy top-1 agreement on disjoint documents. Publish the averaging rule, token count, document count and confidence intervals resampled by document.
2. **Capabilities.** Score reasoning, code, multilingual, tool-use and visual tasks separately. Retain per-task denominators, reference scores and paired differences. Mark vision coverage and evaluation eligibility for each artifact.
3. **Resource cost.** Record target, auxiliary vision and drafter bytes separately. For builds, report calibration examples and tokens, device type and count, wall time, accelerator-hours, peak memory per accelerator, and peak host RAM. Tag estimates and publisher reports. Keep runtime memory under fixed context and batch conditions in its own column.
4. **Runtime fidelity.** Read back packed integers and scales, then compare fixed layer outputs and logits from each engine against the reference arithmetic. Record runtime, revision and hardware per component. Disclose any precision conversion required by the runtime.
