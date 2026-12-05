# Inkling-2-Mini quantization experiments

To compare one-shot INT4 methods on Inkling-2-Mini, start with Tech2wild RTN, Pentium95 GPTQ and Ar4ikov AWQ. All three quantize the routed experts in groups of 128 weights and occupy 16.47–16.61 GB. Historical PTQR occupies 14.94 GB and also quantizes language projections and vision. A comparison across those four answers what each complete release delivers. Isolating the training method requires matching the tensor coverage and activation precision.

The collection holds 14 pinned releases. Each copy begins with `Eval-` and the publisher’s name. The registry identifies the source and mirror commits, target filenames, byte counts, SHA-256 digests and separate vision or drafter assets. EXL3 is pinned to its weight-bearing `sc_4.10bpw` branch. Head-to-head quality measurements are pending. [Browse the checkpoints](https://huggingface.co/collections/voodooquant/ptqr-evaluations-inkling-2-mini-6b148b5a1921e6cad75e3aa0) · [Open the checkpoint registry](inkling-2-mini.json)

## Checkpoints ready for evaluation

Sizes use decimal GB and count the selected target shards, including embedded vision tensors. Separately packaged vision and drafter files have their own entries in the registry. W4A8 means four-bit weights and eight-bit activations. G128 means one quantization group per 128 input weights.

| Publisher and method | Target GB | Comparison |
| --- | ---: | --- |
| [Thinking Machines native release](https://huggingface.co/voodooquant/Eval-thinkingmachines-Inkling-2-Mini) | 19.53 | Reference with native NVFP4 and MXFP8 experts |
| [VoodooQuant historical PTQR](https://huggingface.co/voodooquant/Eval-voodooquant-Inkling-2-Mini-INT4-PTQR) | 14.94 | Learned W4A8 language projections and experts, INT8 vision |
| [Tech2wild RTN](https://huggingface.co/voodooquant/Eval-Tech2wild-Inkling-2-Mini-W4A16) | 16.47 | Expert-only symmetric INT4, G128, weight-MSE scale search |
| [Pentium95 GPTQ](https://huggingface.co/voodooquant/Eval-Pentium95-Inkling-2-Mini-W4A16-g128-gptq) | 16.56 | Expert-only asymmetric INT4, G128, GPTQ fit with AWQ packing |
| [Ar4ikov AWQ](https://huggingface.co/voodooquant/Eval-Ar4ikov-Inkling-2-Mini-AWQ-W4A16-ASYM-INT4) | 16.61 | Expert-only asymmetric INT4, G128 |
| [MLX Community affine INT4](https://huggingface.co/voodooquant/Eval-mlx-community-Inkling-2-Mini-4bit) | 17.31 | Affine G64 |
| [Unsloth bitsandbytes NF4](https://huggingface.co/voodooquant/Eval-unsloth-Inkling-2-Mini-unsloth-bnb-4bit) | 15.56 | Normalized four-bit codebook |
| [turboderp EXL3](https://huggingface.co/voodooquant/Eval-turboderp-Inkling-2-Mini-exl3-4.10bpw) | 14.29 | 4.10-bpw branch, native ExLlamaV3 track |

## llama.cpp and fork comparisons

Two files with Q4 in the name can store their routed experts in different formats. Inkling has 48 packed expert tensors across its 24 physical layers. For example, Bartowski’s Q4_0 uses integer formats for all 48. Unsloth’s UD-Q4_K_XL uses NVFP4 or Q8_0 for every one. A slash below separates independently loadable variants. Bits per weight (bpw) describes the whole-file storage budget where reported.

| Publisher and file | Target GB | Representation |
| --- | ---: | --- |
| [Bartowski Q4_0 / Q4_K_M](https://huggingface.co/voodooquant/Eval-bartowski-Inkling-2-Mini-GGUF) | 15.06 / 18.66 | Q4_0 has 45 Q4_0 and three Q4_1 expert tensors. Q4_K_M gives an imatrix mixed-type alternative. |
| [Unsloth UD-Q4_K_XL / UD-IQ4_XS](https://huggingface.co/voodooquant/Eval-unsloth-Inkling-2-Mini-GGUF) | 17.63 / 15.73 | The XL file carries 40 NVFP4 and eight Q8_0 expert tensors. |
| [AtomicChat AD-IQ4_XS](https://huggingface.co/voodooquant/Eval-AtomicChat-Inkling-2-Mini-GGUF) | 15.00 | Equal counts of IQ4_NL and IQ4_XS routed-expert tensors. |
| [ik_llama.cpp IQ4_KS / IQ4_KT](https://huggingface.co/voodooquant/Eval-ji-farthing-Inkling-2-Mini-ik-llama-GGUF) | 14.53 / 13.75 | Text-only targets. IQ4_KT is the trellis variant. |
| [Community GSQ-RCO IQ4_XS](https://huggingface.co/voodooquant/Eval-abenzerps-Inkling-2-Mini-GSQ-RCO-GGUF) | 13.58 | 4.15 whole-file bpw. The expert mix includes NVFP4, three-bit IQ and IQ4_NL. |
| [ISTA-DASLab GSQ-RCO IQ3_S](https://huggingface.co/voodooquant/Eval-ISTA-DASLab-Inkling-2-Mini-GSQ-RCO-GGUF) | 11.43 | Authors’ lower-budget reference at 3.50 bpw. |

For IQ3_S and IQ3_XXS, the MACaQ appendix measures what each refinement adds to the starting GGUF. Its variants use scalar flips, block codeword updates, or block updates with shared-scale fitting. The protocol links a published Inkling IQ3_XXS baseline. [llama.cpp refinement comparison](macaq.md#weight-only-llamacpp-refinement)

## Controlled builds

Use the same decoded native weights, group axis, source revision, training documents, held-out documents and component coverage. Start with routed experts only to match the three published one-shot targets. Repeat on experts and language projections to match the historical PTQR text coverage. Match the student activation grid wherever the alternative supports it. Record exclusions and take an engine-independent fidelity measurement before comparing engine outputs.

| Experiment | Question | Upstream implementations |
| --- | --- | --- |
| Absmax RTN, scales only, rounding only, strict scales and rounding | How much does each degree of freedom buy with the same inputs? Cross dither on/off and initial scale search separately. | [PTQR fit modes](../src/ptqr/fit.py) |
| NeUQI, NeUQI + LDLQ, HQQ, QQQ | Compare the Hy4 group-scale and offset search, error compensation, data-free optimization and one-shot W4A8. | [Hy4 NeUQI](https://github.com/curvedinf/int8-vllm/blob/0823856f80964ffc1758e1d3afaae54cd85b4347/vllm/models/hy_v4_flash/neuqi.py) · [NeUQI](https://github.com/efsotr/NeUQI) · [HQQ](https://github.com/dropbox/hqq) · [QQQ](https://github.com/HandH1998/QQQ) |
| Coverage-matched GPTQ and AWQ | Do the differences survive matched tensor coverage, precision and calibration? | [GPTQ](https://github.com/IST-DASLab/gptq) · [AWQ](https://github.com/mit-han-lab/llm-awq) |
| GPTAQ, Qronos, HIGGS, QuaRot | Test propagated activation error, transformed grids and rotated W4A4. | [GPTAQ](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ) · [AMD Qronos](https://github.com/amd/Quark/blob/release/0.13/quark/torch/algorithm/qronos/qronos.py) · [HIGGS](https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/higgs.py) · [QuaRot](https://github.com/spcl/QuaRot) |
| OCP MXFP4 W4A4 | Compare MACaQ and its rounding controls with MR-GPTQ, FlatQuant, QuaRot using RTN or GPTQ, and DuQuant++ using RTN or GPTQ. | [Procedures and source implementations](macaq.md#four-bit-weights-and-activations) |
| SpQR, SqueezeLLM, GPTVQ, QuIP# | Compare sparse outliers, nonuniform levels and vector or lattice codebooks at matched total bytes. | [SpQR](https://github.com/Vahe1994/SpQR) · [SqueezeLLM](https://github.com/SqueezeAILab/SqueezeLLM) · [GPTVQ](https://github.com/qualcomm-ai-research/gptvq) · [QuIP#](https://github.com/Cornell-RelaxML/quip-sharp) |
| AdaRound, AutoRound, FlexRound | Compare learned rounding directly. | [AdaRound](https://proceedings.mlr.press/v119/nagel20a.html) · [AutoRound](https://github.com/intel/auto-round) · [FlexRound](https://github.com/robotseye/FlexRound_LRQ) |
| OmniQuant, SpinQuant, EfficientQAT, AQLM/PV-tuning | Compare trainable transformations, rotations, larger weight updates and fitted codebooks. | [OmniQuant](https://github.com/OpenGVLab/OmniQuant) · [SpinQuant](https://github.com/facebookresearch/SpinQuant) · [EfficientQAT](https://github.com/OpenGVLab/EfficientQAT) · [AQLM/PV](https://github.com/Vahe1994/AQLM) |

## Published build costs

Four Inkling publishers describe the calibration work used to produce their releases. Peak build memory and elapsed time are separate fields. A null in the registry means the reviewed source did not disclose that value. [Resource fields and sources](inkling-2-mini.json)

| Inkling release | Calibration reported by the publisher |
| --- | --- |
| Tech2wild RTN | Scale search uses the weights alone. [Source](https://huggingface.co/Tech2wild/Inkling-2-Mini-W4A16/blob/88dbe19ae2f9db291c78ba29db9476f7274de7ac/README.md) |
| Pentium95 GPTQ | About 166,000 tokens. [Source](https://huggingface.co/Pentium95/Inkling-2-Mini-W4A16-g128-gptq/blob/080d6da31ad3368370e6e87daca9523910fea9a6/README.md) |
| Ar4ikov AWQ | 64 samples of up to 1,024 tokens each. [Source](https://huggingface.co/Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4/blob/cefb5471184f37ce459877174e234b651f1d4773/README.md) |
| AtomicChat AD | 4.76 million tokens for the importance matrix. [Source](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF/blob/c598e1f549dbd06b8a5bb3141ca82db88258cfc5/README.md) |

The following authors report build time for other model families. Device capacity and measured peak allocation have different meanings when budgeting an Inkling build.

| Method and original scope | Published compute | Memory evidence |
| --- | --- | --- |
| GPTQ, 175B GPT model, three or four bits | About four GPU-hours. [Paper](https://arxiv.org/abs/2210.17323) | Peak build allocation unreported in the cited statement |
| OmniQuant, Llama 2 family 7B–70B, 128 samples | One A100 for one to sixteen hours across model sizes. [Paper](https://arxiv.org/abs/2308.13137) | 40 GB device capacity, peak allocation unspecified |
| EfficientQAT, Llama 2 70B, two bits | One A100 for 41 hours. [Paper](https://arxiv.org/abs/2407.11062) | 80 GB device capacity, peak allocation unspecified |
| AQLM, default 7B configuration | About one day on one A100, or about 14.5 hours on two GPUs in the authors’ example. [Implementation notes](https://github.com/Vahe1994/AQLM#quantization-time) | Peak build allocation unspecified in the timing example |

The MACaQ paper pairs build time with perplexity for several methods on the same GPU. It also reports device memory used during a streamed 122B expert build. Those records and the original FlatQuant calibration cost are available alongside the corresponding procedures. [Published cost and quality](macaq.md#published-cost-and-quality)

## Status of measurements

No common-protocol jobs have been run. For each future result, record source and artifact SHA, seed, tokenizer and template, calibration and holdout revisions, component coverage, weight and activation precision, dataset-level quality, build resources and the runtime used for evaluation. Keep publisher-reported measurements and independent replications in separate rows. [Paper protocol](../paper/README.md)
