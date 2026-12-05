# Inkling-2-Mini comparisons from the MACaQ paper

MACaQ and PTQR both use calibration inputs to decide how to round weights. MACaQ also changes the basis of a projection and quantizes its inputs to FP4. To learn which part helps, the Inkling study will compare methods within the same four-bit format first, then compare their quality, storage and build cost with integer PTQR. The procedures below come from version 2 of the paper. All Inkling measurements are pending. [MACaQ paper](https://arxiv.org/abs/2611.10649v2) · [Inkling reference and protocol](../paper/README.md#reference-and-comparisons)

## Four-bit weights and activations

Table 1 compares seven quantized configurations. Each uses OCP MXFP4 for both weights and activations, with 32 E2M1 values sharing one E8M0 power-of-two scale. Use the same decoded Inkling source, routed expert tensors and held-out documents for each. The authors also use expert-only coverage for their mixture-of-experts models. QuaRot and FlatQuant have integer implementations as well, so record the arithmetic used by each build. [Paper comparison](https://arxiv.org/html/2611.10649v2#Sx3.T1) · [Scale-format details](https://arxiv.org/html/2611.10649v2#chapter0.A2.SSx2)

| Procedure | What changes under the same MXFP4 format | Source |
| --- | --- | --- |
| QuaRot + RTN | Apply the Hadamard rotations and round weights to nearest. | [QuaRot](https://github.com/spcl/QuaRot/tree/5008669b08c1f11f9b64d52d16fddd47ca754c5a) |
| QuaRot + GPTQ | Keep the rotations and use GPTQ error compensation for the weight assignment. | [QuaRot](https://github.com/spcl/QuaRot/tree/5008669b08c1f11f9b64d52d16fddd47ca754c5a) |
| FlatQuant | Learn layer-specific affine transforms from calibration data before quantization. | [FlatQuant](https://github.com/ruikangliu/FlatQuant/tree/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1) |
| MR-GPTQ | Combine block-local Hadamard rotations with GPTQ adapted to FP4. | [FP-Quant](https://github.com/IST-DASLab/FP-Quant/tree/d2e3092f968262c4de5fb050e1aef568a280dadd) |
| DuQuant++ + RTN | Choose outlier-aware rotations within 32-channel blocks, then round. | [DuQuant++](https://github.com/Hsu1023/DuQuant-v2/tree/6c13ec07a3241f2d4ad6415a06403aef43919db9) |
| DuQuant++ + GPTQ | Use the same rotation procedure and enable the GPTQ weight fit. | [DuQuant++](https://github.com/Hsu1023/DuQuant-v2/tree/6c13ec07a3241f2d4ad6415a06403aef43919db9) |
| MACaQ with Flip-Refinement | Balance channels, apply a block Hadamard transform, select block exponents using the calibration Hessian, then refine individual FP4 codes. | [MACaQ quantizer](https://github.com/huawei-csl/MACaQ/tree/7bf8e7642d9f47536f552881e1c2e2afc15a6bba/quantize) |

For Inkling, decode each native expert projection and collect the inputs actually routed to it, including repeated visits to shared layers. The project’s example supplies one such projection. Whole-model integration of the seven procedures is pending. [Inkling expert example](inkling-expert.example.json)

**Rounding controls.** Start with untransformed MXFP4 RTN. Follow Table 5’s cumulative comparison by adding Hessian-weighted exponent selection, then the 32-channel rotation, then online channel scaling, then Flip-Refinement. Holding the transforms and exponents fixed for the last pair isolates the effect of revisiting codes. Table 7 also gives a data-free control with only rotation and exponent screening. Record the calibration token count and flip limit independently. The main paper settings are 200,000 tokens and up to 128 flips per output row. [Ablation](https://arxiv.org/html/2611.10649v2#Sx3.T5) · [Fit settings](https://arxiv.org/html/2611.10649v2#Sx2.SSx8) · [Budget sweep](https://arxiv.org/html/2611.10649v2#chapter0.A2.T7)

## Weight-only llama.cpp refinement

Appendix C applies channel scaling and a Hadamard transform before GGUF quantization. The corresponding activation transform runs in the authors’ patched llama.cpp. Its comparisons cover **IQ3_S with plain or importance-matrix initialization**, and **IQ3_XXS with importance-matrix initialization**. These three-bit formats extend the study below its primary four-bit budget. [Appendix C and Table 8](https://arxiv.org/html/2611.10649v2#chapter0.A3.T8) · [GGUF refinement implementation](https://github.com/huawei-csl/MACaQ/tree/7bf8e7642d9f47536f552881e1c2e2afc15a6bba/llamacpp/refine)

For each initialization, retain the starting artifact and compare three updates on identical captures. The scalar variant allows up to 512 legal single-coordinate flips. The block variant makes eight sweeps over codewords and signs. A third variant also fits the shared sub-block and super-block scales during those sweeps. The paper used one million calibration tokens. Shared-scale fitting sometimes lowered calibration error while worsening held-out perplexity. [Procedure and results](https://arxiv.org/html/2611.10649v2#chapter0.A3)

Two public Inkling releases provide ready-made comparisons. InterpreticAI documents importance-matrix IQ3_XXS. Bouroo documents MXFP4 expert weights with Q8_0 attention. Neither card documents MACaQ’s activation transforms or Flip-Refinement. We found no Inkling release documenting the complete MACaQ procedure in the authors’ collection or the Hub metadata reviewed on December 5, 2026. [InterpreticAI checkpoint](https://huggingface.co/InterpreticAI/Inkling-2-Mini-IQ3_XXS-GGUF/blob/4f7704c490494f1448b1011ba1a5104622c31e03/README.md) · [Bouroo checkpoint](https://huggingface.co/bouroo/Inkling-2-Mini-MXFP4/blob/7a987f94ca2cea6014c13684580d66ec11e665ad/README.md#quantization-detail) · [Authors’ releases](https://huggingface.co/collections/huawei-csl/macaq)

## Published cost and quality

The authors timed Llama-3-8B builds on one 96 GB GPU. At roughly 8,000 calibration tokens the following results pair build time with WikiText-2 perplexity. The GPTQ runs each saw four sequences of 2,048 tokens. MACaQ used a token stream and at most 32 flips per row. The GPU’s 96 GB capacity is known. Peak build memory for these individual runs and peak host RAM were unreported. [Table 7](https://arxiv.org/html/2611.10649v2#chapter0.A2.T7) · [Hardware and evaluation setup](https://arxiv.org/html/2611.10649v2#Sx3)

| Llama-3-8B procedure | Build time | WikiText-2 perplexity |
| --- | ---: | ---: |
| Plain MXFP4 RTN, zero calibration tokens | 2.2 s | 8.29 |
| MACaQ | 31.3 s | 6.97 |
| MR-GPTQ | 219.5 s | 7.39 |
| DuQuant++ + GPTQ | 308.5 s | 7.57 |

Other public measurements have different scopes.

| Procedure and scope | Reported cost | Source |
| --- | --- | --- |
| MACaQ, Qwen3.5-122B-A10B experts, 512K calibration tokens and 32 flips | 64 minutes on one 96 GB GPU, with 32.5 GB of device memory used during quantization. | [Large-model experiment](https://arxiv.org/html/2611.10649v2#Sx3.SSx2) |
| MACaQ GGUF block refinement, one large down projection | About 5–8 seconds for eight sweeps. The FP32 score matrix occupied 84 MB at the cited shape. This is one intermediate allocation. | [Appendix C cost analysis](https://arxiv.org/html/2611.10649v2#chapter0.A3.SS0.SSS0.Px4) |
| FlatQuant, original integer Llama-3-8B calibration | About 0.9 hours on one GPU and about 26 GB of device memory for the default fit. | [FlatQuant paper](https://arxiv.org/html/2410.09426) |
| QuaRot on Qwen3-14B, independently timed by the ReQuant authors | 15.6 minutes with RTN and 31.4 minutes with GPTQ. This study timed integer quantization. Table 10 gives no peak memory for these runs. | [ReQuant timing table](https://arxiv.org/html/2608.07019v1#A2.T10) |

For the plain DuQuant++ configuration, the MACaQ paper gives quality scores only. Its build-time series covers the GPTQ variant. [Quality table](https://arxiv.org/html/2611.10649v2#Sx3.T1) · [Timing table](https://arxiv.org/html/2611.10649v2#chapter0.A2.T7)

## Other procedures discussed in the paper

These methods have different native formats or granularity. They enter the Inkling study as additional comparators. The MACaQ paper’s seven-way MXFP4 result applies to the rows above.

| Comparison | What it contributes | Sources |
| --- | --- | --- |
| OBQ from Optimal Brain Compression, GPTQ and the original QuIP | Hessian-guided weight assignment and error compensation, with incoherence processing in QuIP. The registry also lists the later QuIP# separately. | [OBC and OBQ](https://github.com/IST-DASLab/OBC) · [GPTQ](https://github.com/IST-DASLab/gptq) · [QuIP](https://github.com/Cornell-RelaxML/QuIP) |
| QuantEase and CDQuant | Weight-only coordinate descent. QuantEase reports about three hours for Falcon-180B on one A100. CDQuant reports timings by precision, layer family and GPU count, including its block-coordinate variant. | [QuantEase implementation](https://github.com/linkedin/QuantEase) · [QuantEase costs](https://arxiv.org/abs/2309.01885) · [CDQuant paper](https://arxiv.org/html/2406.17542) |
| SmoothQuant, AWQ and SINQ | Compare channel balancing, activation-aware weight scaling and calibration-free weight normalization at their stated precisions. SmoothQuant’s original reference is W8A8. | [SmoothQuant](https://github.com/mit-han-lab/smoothquant) · [AWQ](https://github.com/mit-han-lab/llm-awq) · [SINQ](https://github.com/huawei-csl/SINQ) |
| DuQuant, SpinQuant, block rotation for MXFP4, PeRQ and CAT | Compare dual transforms, learned rotations, within-block rotations, permutation before rotation, and covariance-based concentration–alignment transforms. | [DuQuant](https://github.com/Hsu1023/DuQuant) · [SpinQuant](https://github.com/facebookresearch/SpinQuant) · [Block rotation](https://proceedings.mlr.press/v306/shao26g.html) · [PeRQ implementation](https://github.com/Xilinx/brevitas/tree/e13073814c1806e1a53ae91bed0fc8f10cd61c7b/src/brevitas_examples/papers/perq) · [CAT paper](https://proceedings.mlr.press/v306/federici26a.html) |
| NVFP4 quantization-aware distillation (QAD) | A training-based comparator. Table 3 uses an official diffusion checkpoint and reports peak inference VRAM. An Inkling build would need a teacher, training budget and its own memory measurement. | [MACaQ Table 3](https://arxiv.org/html/2611.10649v2#Sx3.T3) · [NVIDIA QAD report](https://research.nvidia.com/labs/nemotron/files/NVFP4-QAD-Report.pdf) · [Model Optimizer training code](https://github.com/NVIDIA/Model-Optimizer/tree/d63def425b15f7f2a158617acf74a6b030bbc066/examples/llm_qat) |
