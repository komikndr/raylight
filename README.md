# Raylight

Raylight. Using Ray Worker to manage multi GPU sampler setup. With XDiT-XFuser and FSDP to implement parallelism.

*"Why buy 5090 when you can buy 2x5070s"-Komikndr*

[![Deploy on Runpod](https://img.shields.io/badge/Deploy_on-Runpod-673AB7?style=for-the-badge)](https://console.runpod.io/hub/template/b5e3loelx8?ref=yruu07gh)

The template includes ComfyUI, Raylight and example workflows. Open ComfyUI on port `8188` or run `raylight list` in a JupyterLab terminal on port `8888` to choose a model to download.

## UPDATE

<details><summary><strong>Click to expand changelog</strong></summary>

- Experimental USP paths: Ming-Image, Z-Image PixelSpace, MageFlow, and Wan 2.2 RelayVSR. RelayVSR distributes spatial rows within each temporal chunk and retains native window attention.
- FLUX.3 USP: Add dedicated sequence parallelism with native block operations, reference-image handling, and CFG integration.
- MiniMax H3 optimization: Add FP16 attention/MLP, FP32 residuals, token chunking, and local embedding/output-head computation. (credit: Kanislo)
- MiniMax Fun ControlNet: Add Raylight integration with correct full-sequence control metadata. (credit: Kanislo)
- Distributed VAE decoding: Split stock H3 videos by temporal chunk and short clips or stills by tile row. Keep the VAE resident when VRAM allows. Sol-H3-VAE uses native decoding. (credit: Kanislo)
- Load VAE (Ray): Output both a worker VAE and a host VAE. Connecting `ray_vae` to Distributed VAE (Ray) overrides `vae_name`. (credit: Kanislo)
- VAE Decode Audio (Ray): Decode audio on the last worker and release its VAE with worker VRAM cleanup. (credit: Kanislo)
- Decode progress and cancellation: Add progress, cooperative cancellation, failure detection, and cleanup across distributed decode stages. (credit: Kanislo)
- Sampler progress and previews: Relay worker progress/previews to ComfyUI and fix black video previews. (credit: Kanislo)
- Worker recovery: Improve cancellation, dead-worker detection, actor recovery, and process teardown. (credit: Kanislo)
- FSDP memory fixes: Improve CPU offloading, quantized shard cleanup, checkpoint lifetimes, and native cleanup integration. (credit: Kanislo)
- Quantized loading: Default to sequential loading for lower peak RAM; add opt-in parallel loading. (credit: Kanislo)
- Experimental MXFP8: Add FSDP gathering and reconstruction support for MXFP8 weights and scales.
- Experimental FSDP: Load and gather packed ConvRot W4A4 (`convrot_w4a4`), W3A8 (`w3a8_int8`), W4A8 (`asym_w4a8_int8`), W5A8 (`w5a8_int8`), and W6A8 (`w6a8_int8`) checkpoint weights.
- Experimental FSDP: Load Kitchen-format `awq_w4a16` and `svdquant_w4a4` linears with fp16/bf16 compute. SVDQuant accepts row-major and tile-packed weights. Requires a Comfy Kitchen build with the corresponding layout.
- Attention improvements: Add Kitchen INT8 attention (ring_degree=1), nested patch-scope fixes, and ring-attention LSE correction. (credit: Kanislo)
- NUMA placement: Add optional GPU-local CPU affinity and preferred host-memory placement, disabled by default. (credit: Kanislo)
- Worker controls: Add VRAM budgets, collective timeouts, selectable pinned memory, and Kill Ray (from Init). (credit: Kanislo)
- Workflow caching: Fix stale model, LoRA, and patch state when switching cached branches; restore required ControlNet/VAE resources.
- Configuration: Introduce immutable, typed RaylightConfig shared by worker startup and recovery.
- Breaking change: Remove PipeFusion nodes and runtime paths; affected workflows require migration.
- Prevent materialized view FSDP using direct DTensor class instead of sugarcoated PyTorch handler thanks to https://github.com/StanLukuvka for insight.
- **BETA** Qwen 2.1 Image USP.
- Fix bug with PDD Lora Minimax.
- Custom attention implementation that can run on top of USP (such example is Minimax SLA)
- Minimax SLA thanks to https://github.com/Karmabu.
- LTX 2.5
- Wan Animate 2
- Minimax H3
- Fix Dist VAE
- Add More ComfyUI - Raylight model model helper parity
- Add Bernini R support
- Add Comfy Aimdo support, can be disable with `--disable-dynamic-vram`
- [BETA] Add LTXV Custom nodes expansion with Raylight compatibility
- DP Latent Noise List, FSDP, and DP improvement, added by avtc
- Add WanT2V Causal
- Experimental : ControlNet support, by avtc
- Experimental : Unified Parallel sampler, now all parallel type can be use at the same time, USP x DP x CFG x FSDP
- ERNIE and Anima support
- GPU Selector: add `GPU_SELECT` input to `RayInitializerAdvanced` to restrict Ray workers to specific GPUs (for example `0,1,2`, or leave empty for all GPUs), credit to [avtc](https://github.com/avtc)
- Multi-Prompt DP: add `DPConditioningList` node for per-GPU conditioning in Data Parallel mode, credit to avtc
- `mmap` option for reduce RAM, with GGUF variant implementation by avtc
- Docs: add developer docs for FSDP, USP, CFG, and expansion modules
- Now TensorCoreFP8 and NVFP4 works in FSDP2, check on [CK-Distributed](https://github.com/komikndr/comfy-kitchen-distributed)
- LTX-2/ LTX2.3 USP
- Kandinsky5 model
- Fix FSDP error cause by Ray cannot pickle None type return by `comfy.supported_models_base.BASE.__getattr__`
- TeaCache and EasyCache added thanks to [rmatif](https://github.com/rmatif/raylight/tree/easycache)
- Flux2, Hunyuan 1.5 USP, FSDP
- Fix broken tqdm progress bar
- AMD ROCm Aiter attention
- Z Image, Lumina, Model USP FSDP
- SDXL and SD 1.5 supported through CFG
- New parallelism, CFG. Check models note below about Flux or Hunyuan
- Qwen Image fix for square dim
- Hunyuan Video support for FSDP and USP
- Chroma/Radiance support for FSDP and USP
- GGUF support thanks to [City96](https://github.com/city96/ComfyUI-GGUF). The GGUF loader automatically uses experimental FSDP when enabled in Ray Actor Init.
- Reworked the entire FSDP loader. Model loading should now be more stable and faster,
  as Raylight no longer kills active workers to reset the model state.
  Previously, this was necessary because Comfy could not remove FSDP models from VRAM, which caused memory leaks.
- No need to install FlashAttn.
- SageAttn is now supported.
- Full FSDP support for Wan, Qwen, Flux, and Hunyuan Video.
- Full LoRA support.
- FSDP CPU offload, analogous to block swap/DisTorch.

</details>


## Table of Contents
- [Raylight](#raylight)
- [UPDATE](#update)
- [First time using Raylight](#first-time-using-raylight)
- [Documentation](#documentation)
- [What exactly is Raylight](#what-exactly-is-raylight)
- [Raylight vs MultiGPU vs ComfyUI Worksplit vs ComfyUI-Distributed](#raylight-vs-multigpu-vs-comfyui-worksplit-branch-vs-comfyui-distributed)
- [RTM and Known Issues](#rtm-and-known-issues)
- [Operation](#operation)
- [Tested GPU](#gpu-architectures)
- [Supported Models](#supported-models)
- [FSDP Supported Weight](#fsdp-supported-weight)
- [Scaled vs Non-Scaled Models](#scaled-vs-non-scaled-models)
- [Attention](#attention)
- [Example Wan](#wan-t2v-13b)
- [Benchmark](#5090-vs-rtx-2000-ada)
- [Installation](#installation)
- [Support Me](#support)

## First time using Raylight

**Having trouble with Raylight? Run diagnostics.** From your ComfyUI folder, use the same Python environment that starts ComfyUI:

```bash
cd custom_nodes/raylight
python diag.py
```

Raylight Diag checks dependencies, GPU visibility, peer-to-peer (P2P) access and Ray workers. It runs even if ComfyUI cannot load Raylight. It doesn't install packages or load models. See [Installation](#installation) if dependencies are missing.

### Getting less speed than expected?

Stop other GPU workloads first. Use the GPU numbers shown by `python diag.py`:

```bash
python diag.py --benchmark                 # All visible GPUs
python diag.py --benchmark --gpus 0,1      # A specific pair
python diag.py --compare-p2p --gpus 0,1    # Current settings vs. NCCL P2P disabled
```

The benchmark measures how quickly data actually moves between GPUs. PCIe slot width, topology, model size and sequence length all affect scaling.

| Goal | Where to start |
|---|---|
| Fit a model that exceeds one GPU's VRAM | FSDP. Check all-gather times for the cost of fetching weights. |
| Speed up long sequences or high-resolution video | Ulysses (all-to-all) or Ring (send/receive). Compare warm runs of the same workflow. |
| Run positive and negative guidance together | CFG parallelism when the workflow evaluates both branches. |
| Generate more independent images or videos per hour | Data parallelism. Each GPU handles a separate job. Or just start another Comfy on different GPU. |

For a [GitHub issue](https://github.com/komikndr/raylight/issues), run `python diag.py --benchmark --report` and attach `raylight_diag.txt`. This also saves `raylight_diag.json` locally. Nothing is uploaded automatically.

## Documentation

For developers and advanced users, see the [docs](docs/) folder for detailed guides on USP, CFG, FSDP, and expansion modules.
- Top most head is `dev`, pr merge into `dev` or any custom branch name e.g `komikndr:raylight/feat-something` <- `john_doe:raylight/feat-something`, DONT MERGE INTO MAIN
- If commit message contain "Partial: " it meaant the code is finished, tested on single worker, but not yet being tested in parallel setup.

## What exactly is Raylight

Raylight is a parallelism node for ComfyUI, where the tensor of an image or video sequence
is split among GPU ranks. Raylight, as its partial namesake, uses [Ray](https://docs.ray.io/en/latest/ray-core/walkthrough.html)
to manage its GPU workers. [Introduction to Raylight on Youtube](https://youtu.be/KQxrkJAV4eI?si=JHjZAKZ3RGBCtmFx)

<img width="834" height="1276" alt="image" src="https://github.com/user-attachments/assets/6a79e980-1111-4e31-b6cb-7b6ff35eb766" />

So how does it split among the ranks? It uses Unified Sequence Parallelism (USP), embedded inside
[XDiT](https://github.com/xdit-project/xDiT), a core library of Raylight that splits and allgathers tensors among GPU ranks.

Unfortunately, although it splits across GPUs, each GPU must still load the full model weight.
And let's be honest, most of us do not have a 4090 or 5090. In my opinion, buying a second 4070
is monetarily less painful than buying a 5090. This is where [FSDP](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html) comes in.
Its job is to split the model weights among GPUs.

**TLDR:** Raylight is multi-GPU nodes for Comfy, USP for splitting the work, and FSDP for splitting the model weights.

### Raylight vs MultiGPU vs ComfyUI Worksplit branch vs ComfyUI-Distributed
- [MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)
  Loads models selectively on specified GPUs without sharing workload.
  Includes CPU RAM offloading, which also benefits single-GPU users.

- [ComfyUI Worksplit branch](https://github.com/comfyanonymous/ComfyUI/pull/7063)
  Splits workload at the CFG level, not at the tensor level.
  Since most workflows use `CFG=1.0` like Wan with Lora, this approach provides limited use cases.

- [ComfyUI-Distributed](https://github.com/robertvoy/ComfyUI-Distributed)
  Distribute jobs among workers. Run your workflow on multiple GPUs simultaneously with varied seeds.
  Easily connect to local/remote/cloud worker like RunPod.

- **Raylight**
  Provides both tensor split in sequence parallelism (USP), CFG parallelism and model weight sharding (FSDP).
  FSDP distributes model weights across GPUs. Speed depends on the workload and [inter-GPU communication](#first-time-using-raylight).

## RTM and Known Issues
- Scroll further down for the installation guide.
- Models without new ComfyUI quantization usually can be sharded using FSDP.
- For NCCL errors, [run diagnostics](#first-time-using-raylight) first. Check the NCCL runtime reported by PyTorch before changing packages.
- By default, Ray workers use NCCL's normal transport selection, so P2P and shared-memory
  transports remain available when supported. Set the following variables to 1 only for
  troubleshooting to disable those transports if NCCL initialization or watchdog failures occur:
  ```bash
  export NCCL_P2P_DISABLE=1
  export NCCL_SHM_DISABLE=1
  ```
  Raylight can run with these settings, but they may hurt performance. Treat them as a
  sanity check to confirm whether Raylight can run, not as recommended defaults.
- Raylight has not been tested with InfiniBand or RoCE. If your system uses either, adjust
  NCCL networking settings as needed. For systems without InfiniBand/RDMA, this can be used
  for troubleshooting:
  ```bash
  export NCCL_IB_DISABLE=1
  ```
- Ray workers remove `backend:cudaMallocAsync` from their inherited
  `PYTORCH_CUDA_ALLOC_CONF` by default. This avoids allocator-related OOMs during
  NCCL collectives while leaving the ComfyUI host process unchanged. To preserve
  `cudaMallocAsync` in Ray workers:
  ```bash
  export RAYLIGHT_KEEP_CUDA_MALLOC_ASYNC=1
  ```
  Other allocator options, such as `expandable_segments:True`, are preserved.
- Quantized FSDP models load one worker at a time by default to limit peak host RAM.
  Enable `parallel_quant_load` on Ray Initializer Advanced to load workers
  concurrently. This can reduce loading time but increase peak host RAM usage.
- Example WF just open from your comfyui menu and browse templates
- **GPU Topology** is very important, not all PCIe in your motherboard is equal.
- VRAM leakage, when using [Ring > 1 instead of Ulysses](https://github.com/feifeibear/long-context-attention/issues/112).
  Solution : just increase Ulysses degree for now.
- For FP8 FSDP communication issues on **CUDA 12**, `nvidia-nccl-cu12==2.28.9` was used as a workaround. Check compatibility with your PyTorch build first.
- The PyTorch version will be `2.8.1` due to relaxed `dtype` constraints when using FSDP. You can still use `2.7.1`
  or earlier. However, FSDP will not be function correctly in those versions.

## Operation

### Mode

**Sequence Parallel**
This mode splits the sequence among GPUs, the full model will be loaded into each GPU.
Use the XFuser KSampler to increase the Ulysses degree according to the number of your GPUs,
while keeping the Ring degree at 1 for small systems.

![USP](docs/images/USP.PNG)

---

**Data Parallel**
The full sequence will be processed independently on each GPU.
Use the Data Parallel KSampler. There are two options, enable FSDP, or disable all options in `Ray Init Actor`.
By disabling them, it will run in DP mode. Both FSDP and DP modes must have the Ulysses and Ring degrees set to
0.

FSDP will shard the weights, but each GPU will still work independently,
as the name suggests, Fully Sharded (Weight) Data Parallel.


Data parallel also can use different prompt per generation using Conditional List

![DP](docs/images/DP.PNG)
![DP_COND_FSDP](docs/images/DP_DPCOND_FSDP.PNG)

---

**Sequence + FSDP**
Activate FSDP, and set the Ulysses degree to the number of GPUs. Use the XFuser KSampler.

![USP_FSDP](docs/images/USP_FSDP.PNG)

---

**Unified Parallel**
This is experimental mode where all type of parallel group can work at a sime time, USP, FSDP, DP, CFG.

![UNIFIED](docs/images/UNIFIED.PNG)
![UNIFIED_DP_COND](docs/images/UNIFIED_DP_COND.PNG)

---


### Side Notes
- **Rule of thumb**, if you have enough VRAM, just use USP, if not, enable the FSDP, and if that is still not enough,
  enable also the FSDP CPU Offload.
- FSDP CPU Offload is intended for systems with very low VRAM, though it will come with a performance hit work akin to
  DisTorch from MultiGPU.
- From `1.6.0` version Raylight will piggy back on ComfyUI Aimdo for non FSDP workload. To disable Aimdo add cli `--disable-dynamic-vram`

## GPU Architectures

### NVidia

1. **Volta** : Use latest Yunchang libs, check notes below.
2. **Turing**: Same as Volta
3. **Ampere**: Tested
4. **Ada Lovelace**: Tested
5. **Blackwell**: Tested

### AMD

1. **MI3XX** : User confirmed working on 8xMI300X using ROCm compiled PyTorch and Flash Attention 2.
2. **MI210** : Personally tested and working on MI210 using ROCm compiled PyTorch and builtin `torch.nn.Functional.SDPA`

### Intel
1. **Arc Pro B60** : Using [LLM Scaler](https://github.com/intel/llm-scaler/blob/main/omni/README.md/#wan22).


## Supported Models

**Wan**
| Model             | USP | FSDP | CFG |
|-------------------|-----|------|-----|
| Wan2.1 14B T2V    | ✅  | ✅   | ✅  |
| Wan2.1 14B I2V    | ✅  | ✅   | ✅  |
| Wan2.1 1.3B T2V   | ✅  | ✅   | ✅  |
| Wan2.1 1.3B Causal AR | ✅ | ❌ | ✅ |
| Wan2.1 Vace       | ✅  | ❌   | ✅  |
| Wan2.1 Bernini R  | ✅  | ❌   | ✅  |
| Wan2.2 5B TI2V    | ❌  | ✅   | ✅  |
| Wan2.2 14B I2V Hi-Lo | ✅ | ✅ | ✅ |
| Wan2.2 14B T2V Hi-Lo | ✅ | ✅ | ✅ |
| Wan2.2 SVI        | ✅  | ✅   | ✅  |

**Flux**
| Model             | USP | FSDP | CFG |
|-------------------|-----|------|-----|
| Flux Dev          | ✅  | ✅   | ❌  |
| Flux Kontext      | ✅  | ✅   | ❌  |
| Flux Krea         | ✅  | ✅   | ❌  |
| Flux 2            | ✅  | ✅   | ❌  |
| Flux 3 Klein      | ✅  | ✅   | ❌  |
| Flux ControlNet   | ✅  | ✅   | ❌  |


**Chroma**
| Model             | USP | FSDP | CFG |
|-------------------|-----|------|-----|
| Chroma            | ✅  | ✅   | ✅  |
| Chroma Radiance   | ✅  | ✅   | ✅  |
| Chroma ControlNet | ✅† | ✅†  | ✅  |


**Qwen**
| Model                 | USP | FSDP | CFG |
|-----------------------|-----|------|-----|
| Qwen Image/Edit       | ✅  | ✅   | ✅  |
| Qwen Image 2.1 (BETA) | ✅  | ❌   | ❓  |
| MageFlow              | ❓  | ❓   | ❓  |
| ControlNet            | ✅  | ✅   | ✅  |


**Z Image, Lumina 2**
| Model             | USP | FSDP | CFG |
|-------------------|-----|------|-----|
| Z Image           | ✅  | ✅   | ✅  |
| Lumina 2          | ✅  | ✅   | ✅  |
| Ming-Image        | ❓  | ❓   | ❓  |
| Z-Image PixelSpace | ❓ | ❓   | ❓  |


**Hunyuan Video**
| Model             | USP | FSDP | CFG |
|-------------------|-----|------|-----|
| Hunyuan Video     | ✅  | ✅   | ❌  |
| Hunyuan 1.5       | ✅  | ✅   | ❌  |
| ControlNet        | ✅† | ✅†  | ❌  |


**Kandinsky5**
| Model             | USP | FSDP | CFG |
|-------------------|-----|------|-----|
| Kandinsky5 I2V    | ✅  | ❓   | ❌  |
| Kandinsky5 T2V    | ✅  | ❓   | ❌  |


**LTX-2**
| Model    | USP | FSDP | CFG |
|----------|-----|------|-----|
| LTX-2    | ✅  | ❓   | ❌  |
| LTX-2.3  | ✅  | ❓   | ❌  |
| LTX-2.5  | ✅  | ❓   | ❌  |


**ERNIE-Image**
| Model              | USP | FSDP | CFG |
|--------------------|-----|------|-----|
| Ernie Image        | ✅  | ✅   | ✅  |
| Ernie Image Turbo  | ✅  | ✅   | ✅  |


**Anima**
| Model              | USP | FSDP | CFG |
|--------------------|-----|------|-----|
| Anima Preview3     | ✅  | ✅   | ❌  |


**MiniMax**
| Model              | USP | FSDP | CFG |
|--------------------|-----|------|-----|
| H3 Ref2VA          | ✅  | ✅   | ❌  |
| H3 FL2VA           | ✅  | ✅   | ❌  |
| H3 Image           | ✅  | ✅   | ❓  |


**PAN2**
| Model        | USP | FSDP | CFG |
|--------------|-----|------|-----|
| PAN2         | ❓  | ❓   | ❓  |


**MOSS Image**
| Model        | USP | FSDP | CFG |
|--------------|-----|------|-----|
| MOSS Image   | ❓  | ❓   | ❓  |


**UNet**
| Model  | USP | FSDP | CFG |
|--------|-----|------|-----|
| SD1.5  | ❌  | ❌   | ✅  |
| SDXL   | ❌  | ❌   | ✅  |

**Legend:**
- ✅ = Supported
- ❌ = Not currently supported.
- ✅† = Code-ready, awaiting ControlNet model weights.
- ❓ = Unverified for this model and mode.
- T = Text
- I = Image
- A = Audio
- V = Video

**Notes:**
- CFG parallel for Flux, Hunyuan, is technically supported by Raylight,
  but since these models do not support conditional batches (CFG = 1), enabling it has no effect.
- MOSS Image USP is code-ready but awaiting parallel runtime validation. Padding rows from the joint and
  reference sequences are excluded from attention.
  The context attention bias (prompt/image weights) keeps affecting the text embedder only.
- Chroma and Hunyuan Video ControlNet support is implemented in the USP/FSDP code paths
  but no ControlNet model weights are currently available in ComfyUI to test with.
- Only one ControlNet model per workflow is supported. To apply the same model with
  different images or strengths, use multiple Apply ControlNet (Ray) nodes connected
  to a single Load ControlNet (Ray) node.

## FSDP Supported Weight


| DType | Status |
|-------|--------|
| Dense FP32, FP16, BF16 | ✅ |
| INT8 tensorwise (ConvRot) | ✅ |
| Scaled FP8 E4M3 | ✅ |
| FP8 E5M2 | ❓ |
| MXFP8 | ✅ |
| NVFP4 | ✅ |
| Grouped W4A8 INT8 | ✅ |
| W6A8 INT8 | ✅ |
| ConvRot W4A4 | ❓ |
| AWQ W4A16 | ❓ |
| SVDQuant W4A4 | ❓ |
| Grouped W3A8 / W5A8 | ❓ |
| GGUF | ❓ |

**Notes:**
Status applies to diffusion checkpoint weights, not attention or compute dtype. ✅ = supported, ❓ = implemented but not GPU-validated, ❌ = unsupported.

## Attention

### Custom attention

| Option | How to enable | When it applies |
|--------|---------------|-----------------|
| Comfy Kitchen INT8 | Select `COMFY_KITCHEN_INT8` under `XFuser_attention` in Ray Init. | Dense INT8 attention after the Ulysses exchange on supported CUDA GPUs. Set `ring_degree=1`. |
| MiniMax H3 SLA | Connect **MiniMax H3 SLA Attention (Ray)** between the Ray model loader and sampler. | Sparse attention for long H3 sequences with `ring_degree=1`. By default, sequences shorter than 8,192 tokens and the final sampling step use the selected dense backend. |

### Backend benchmark

| Attention Variant    | Time (s) |
|----------------------|----------|
| sage_fp8             | 10.75    |
| sage_fp16_cuda       | 11.00    |
| sage_fp16_triton     | 11.17    |
| flash                | 11.24    |
| torch                | 11.36    |

**Notes:**
- Tested on Wan 2.1 T2V 14B 832x480 33 frame 2 RTX 2000 ADA

## Wan T2V 1.3B
<img width="1918" height="887" alt="image" src="https://github.com/user-attachments/assets/57b7cdf5-ebd5-4902-bccd-fa7bbfe9ef8b" />

https://github.com/user-attachments/assets/40deddd2-1a87-44de-98a5-d5fc3defbecd

## Wan T2V 14B on RTX 2000 ADA ≈ RTX 4060 TI 16GB
<img width="1117" height="716" alt="Screenshot 2025-08-20 125936" src="https://github.com/user-attachments/assets/b2ea1621-4be1-4925-8f4a-3ff9542c6415" />

## Qwen Image 20B on RTX 2000 ADA ≈ RTX 4060 TI 16GB , 4x Playback speed up

https://github.com/user-attachments/assets/d5e262c7-16d5-4260-b847-27be2d809920


## 5090 vs RTX 2000 ADA
| Model | Model dtype | Parallelism (when applicable) | CFG | Steps | Resolution (W x H x Frame) | 1× RTX 2000 ADA (s/it) | 2× RTX 2000 ADA (s/it) | 5090 (s/it) |
|--------|-------------|-----------------------------|-----|--------|-----------------------------|-------------------------|-------------------------|--------------|
| SD 1.5 | FP32 | CFG Parallel = 2 | 7 | 20 | 512 × 512 | 0.11 | 0.05 | 0.003 |
| SDXL | FP16 | CFG Parallel = 2 | 8 | 20 | 720 × 1024 | 0.33 | 0.19 | 0.004 |
| Wan 2.1 1.3B T2V LX2V | BF16 | Ulysses = 2 | 1 | 4 | 480 × 832 × 33 | 2.70 | 1.65 | 0.46 |
| Wan 2.1 14B T2V LX2V | FP8 E4M3 | Ulysses = 2 | 1 | 4 | 480 × 480 × 33 | 9.23 | 5.18 | 3.05 |
| Wan 2.1 14B T2V LX2V (FSDP) | FP8 E4M3 | Ulysses = 2 | 1 | 4 | 480 × 640 × 81 | OOM | 22.51 | 3.05 |
| Flux | FP8 E4M3 | Ulysses = 2 | 1 | 20 | 1024 × 1024 | 2.22 | 1.26 | 0.29 |
| Chroma | FP8 E4M3 Scaled | Ulysses = 2 | 3.5 | 25 | 1024 × 1024 | 5.14 | 3.24 | 0.35 |
| Chroma Radiance | FP8 E4M3 Scaled | Ulysses = 2 | 3.5 | 25 | 1024 × 1024 | 8.11 | 4.32 | 0.51 |
| Hunyuan Video T2V | GGUF Q4 | Ulysses = 2 | 1 | 20 | 480 × 832 × 33 | 13.21 | 7.69 | 2.06 |
| Qwen Image (FSDP) | FP8 E4M3 | Ulysses = 2 | 2.5 | 20 | 1024 × 1024 | OOM | 5.68 | 0.98 |

**Notes:**
- **RTX 2000 ADA ≈ RTX 4060 Ti** in performance.
- All benchmarks were executed using **ComfyUI native workflows**, with **no Kijai wrapper** involved.
- **Wan 2.1 14B T2V (FSDP)** is only applicable to **dual RTX 2000 ADA**:
  - **Single RTX 2000 ADA:** OOM
  - **5090:** does not require FSDP
- Results represent the **average of 5 runs**, after warm-up.
- **All speeds are normalized to seconds per iteration (s/it).**
  For models reporting **iterations per second**, we compute `1 / (it/s)` to convert.
- **RTX 2000 ADA topology:** P2P is supported but runs over **SYS** path (NUMA cross-socket),
  meaning **no NVLink is present** and peer bandwidth is reduced.

## Installation

**Manual**
1. Clone this repository under `ComfyUI/custom_nodes`.
2. `cd raylight`
3. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   python diag.py
   ```
4. Restart ComfyUI.

FlashAttention, SageAttention and AITER are optional. Start with PyTorch attention. If you later install a [prebuilt FlashAttention wheel](https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/), match your Python, PyTorch, CUDA and platform versions.

**ComfyUI Manager**
1. Find raylight in the manager and install it.

**Windows**
1. After numerous testing, it still does not work on out of the box PyTorch, however if you want to try:
2. First, build [NCCL](https://github.com/MyCaffe/NCCL) for Windows.
3. Recommended steps:
   - Manually clone the **Raylight** repo
   - Switch to the `dev` branch for now
   - Inside the top-most Raylight folder (where `pyproject.toml` exists), run:

   ```bash
   ..\..\..\python_embeded\python.exe -m pip install -r .\requirements.txt
   ..\..\..\python_embeded\python.exe -m pip install -e .
   ```
4. Advice, just run in WSL, and symlink your ComfyUI model dir from windows to WSL.

## Support
[PayPal](https://paypal.me/Komikndr)
Thanks for the support :) (I want to buy 2nd GPU (5060Ti) so i dont have to rent cloud GPU)
[RunPod](https://runpod.io?ref=yruu07gh)
