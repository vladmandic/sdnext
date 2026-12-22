<div align="center">
<img src="https://github.com/vladmandic/sdnext/raw/dev/ui/assets/logo-transparent.png" width=200 alt="SD.Next: AI art generator logo">

# SD.Next

SD.Next is a state-of-the-art open-source web interface for generating and editing images and video with a wide range of diffusion models. Run it on a variety of NVIDIA, AMD, Intel, Apple Silicon, or CPU setups.

![GitHub Repo stars](https://img.shields.io/github/stars/vladmandic/sdnext?style=for-the-badge)
[![Forks](https://img.shields.io/github/forks/vladmandic/sdnext?style=for-the-badge&color=%2360A5FA)](https://github.com/vladmandic/sdnext/forks)
[![Contributors](https://img.shields.io/github/contributors/vladmandic/sdnext?style=for-the-badge&color=%233B82F6)](https://github.com/vladmandic/sdnext/graphs/contributors)
[![License](https://img.shields.io/github/license/vladmandic/sdnext?style=for-the-badge&color=%232563EB)](LICENSE.txt)

![Last release](https://img.shields.io/github/v/tag/vladmandic/sdnext?style=for-the-badge&color=%231E40AF)
![Last commit](https://img.shields.io/github/last-commit/vladmandic/sdnext?style=for-the-badge&color=%231D4ED8)
![Activity](https://img.shields.io/github/commit-activity/m/vladmandic/sdnext?style=for-the-badge)
[![Dev](https://img.shields.io/github/commits-difference/vladmandic/sdnext?base=master&head=dev&style=for-the-badge&color=%231E3A8A)](https://github.com/vladmandic/sdnext/compare/master...dev)

[![Home](https://img.shields.io/badge/Home-teal?style=for-the-badge&logo=artstation&logoColor=white&color=%2314B8A6)](https://vladmandic.github.io/sdnext/)
[![Code](https://img.shields.io/badge/Code-blue?style=for-the-badge&logo=github&logoColor=white&color=%232563EB)](https://github.com/vladmandic/sdnext)
[![Docs](https://img.shields.io/badge/Docs-purple?style=for-the-badge&logo=gitbook&logoColor=white&color=%237C3AED)](https://vladmandic.github.io/sdnext-docs/)
[![Wiki](https://img.shields.io/badge/Wiki-purple?style=for-the-badge&logo=wearos&logoColor=white&color=%23A78BFA)](https://github.com/vladmandic/sdnext/wiki)
[![Changelog](https://img.shields.io/badge/Changelog-purple?style=for-the-badge&logo=git&logoColor=white&color=%23C4B5FD)](CHANGELOG.md)

[![Discord](https://img.shields.io/discord/1101998836328697867?style=for-the-badge&logo=Discord&logoColor=white&color=%233B82F6&svg=true)](https://discord.gg/VjvR2tabEX)
[![Sponsors](https://img.shields.io/static/v1?label=Sponsor&message=%E2%9D%A4&logo=GitHub&color=%23FB7185&style=for-the-badge)](https://github.com/sponsors/vladmandic)

</div>
<br>

## Quick links

- [Install](https://vladmandic.github.io/sdnext-docs/Installation/)
- [Documentation](https://vladmandic.github.io/sdnext-docs/)
- [Troubleshooting](https://vladmandic.github.io/sdnext-docs/Troubleshooting/)
- [Supported Workflows](#supported-workflows)
- [Supported AI Models](#supported-ai-models)
- [Supported Platforms & Hardware](#supported-platforms-and-hardware)
- [Getting started](#getting-started)
- [Community](#community-and-support)
- [Contributing](#development-and-contributing)

## What you can do

- **Generate and edit:** Create **images** or **videos** from text or images; *edit, inpaint, outpaint, refine, detail*
- **Guide generation:** Use LoRA, ControlNet, IP-Adapters, and Prompt enhancement
- **Enhance and process:** Caption, Tag, Upscale, Interpolate, Colorize, and adjust images
- **Work with models:** Browse [supported models](https://vladmandic.github.io/sdnext-docs/Model-Support/), auto-download from the reference list, or add your own; added models are detected automatically
- **Tune for your hardware:** Use [SDNQ quantization and attention](https://github.com/Disty0/sdnq) and CPU/GPU offloading to manage memory
- **Make it yours:** Choose from multiple [themes](https://vladmandic.github.io/sdnext-docs/Themes/) and interface [languages](https://vladmandic.github.io/sdnext-docs/Dev-Locale), on **desktop** or **mobile**
- **Stay current:** The built-in installer manages dependencies and updates
- **Chat and sessions:** Use conversational commands, persistent sessions, and snapshots for image generation and post-processing in [Chat](https://vladmandic.github.io/sdnext-docs/Chat/)
- **Automate and integrate:** Connect through the [REST API](https://vladmandic.github.io/sdnext-docs/API/) and automate tasks with [Python and JavaScript CLI examples](https://vladmandic.github.io/sdnext-docs/CLI-Tools/)

See [supported workflows](#supported-workflows) and [platform guides](https://vladmandic.github.io/sdnext-docs/Platforms/) for more details.

## Screenshots & Video

[![SD.Next Screenshot Video](https://github.com/user-attachments/assets/97536dca-3d0d-4fcd-80ba-7cdd4dad47b1)](https://github.com/user-attachments/assets/3cdf8066-e708-40e1-8dae-79de88b8022b)
[![SD.Next Screenshot Blank](https://github.com/user-attachments/assets/bb70177a-6a09-43e7-8de6-b8d4ae8c8f46)](https://github.com/user-attachments/assets/bb70177a-6a09-43e7-8de6-b8d4ae8c8f46)
[![SD.Next Screenshot Edit](https://github.com/user-attachments/assets/ed1e37cb-3e0b-43f2-9c24-79cc0c36542f)](https://github.com/user-attachments/assets/ed1e37cb-3e0b-43f2-9c24-79cc0c36542f)
[![SD.Next Screenshot Kanvas](https://github.com/user-attachments/assets/8eaa9c25-96bd-4569-8b9c-63ffdddecb1b)](https://github.com/user-attachments/assets/8eaa9c25-96bd-4569-8b9c-63ffdddecb1b)
[![SD.Next Screenshot Gallery](https://github.com/user-attachments/assets/404493ca-069f-45db-bd9a-f35533965ca1)](https://github.com/user-attachments/assets/404493ca-069f-45db-bd9a-f35533965ca1)
[![SD.Next Screenshot DLSS](https://github.com/user-attachments/assets/b9f0a103-7099-4ae3-9928-ea3ae1204325)](https://github.com/user-attachments/assets/b9f0a103-7099-4ae3-9928-ea3ae1204325)
[![SD.Next Screenshot Scheduler](https://github.com/user-attachments/assets/70721d26-aea5-4128-ba0a-046095108e70)](https://github.com/user-attachments/assets/70721d26-aea5-4128-ba0a-046095108e70)

<br>

## Supported Workflows

- **Generate:** Text-to-image, image-to-image, text-to-video, and image-to-video.
- **Edit:** Image editing, inpainting, outpainting, detailer, and hires/refine.
- **Guide:** LoRA, ControlNet, IP-Adapters, and prompt enhancement.
- **Caption:** Captioning and tagging.
- **Process:** Upscaling, interpolation, colorization, and filters.
- **Queue:** Schedule tasks or add them to the queue.
- Extend workflows with custom scripts and extensions.

## Supported AI Models

SD.Next supports a broad and regularly updated range of models. The examples below are grouped by family and are not an exhaustive list. See the [supported models](https://vladmandic.github.io/sdnext-docs/Model-Support/) and [model specifications](https://vladmandic.github.io/sdnext-docs/Models/).

### Latest

The newest image-model families in SD.Next's reference catalog, grouped by family and release month.

- [Ideogram 4.6 Dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) — Dec 2026
- [vivo BluePixel Turbo](https://huggingface.co/openvivo/BluePixel-Turbo) — Nov 2026
- [Ming-Image 0.2 Design](https://huggingface.co/OzzyGT/ming_image_0_2_design_diffusers) — Nov 2026
- [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) — Nov 2026
- [OpenMOSS MOSS-Image (Base / SFT)](https://huggingface.co/SD-Next/MOSS-Image-Base) — Oct 2026
- [FLUX.3 Image Klein Base](https://huggingface.co/SD-Next/flux-3-image-klein-base) — Oct 2026
- [BRIA FIBO 2.0 Dev](https://huggingface.co/briaai/Fibo-2.0-dev) — Oct 2026
- [BRIA FIBO-Edit 1.5](https://huggingface.co/briaai/Fibo-Edit-1.5-base) — Sep 2026
- [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) — Sep 2026
- [LLaDA-Image](https://huggingface.co/inclusionAI/LLaDA-Image) — Sep 2026

### Popular

Snapshot of current open-weight families selected from community activity and model downloads.

- [Illustrious XL](https://civitai.com/models?query=Illustrious)
- [Pony Diffusion](https://civitai.com/models?query=Pony%20Diffusion)
- [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image-2.1)
- [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
- [Krea 2](https://huggingface.co/CalamitousFelicitousness/Krea-2-Base-Diffusers)
- [Anima](https://huggingface.co/CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers)
- [Stable Diffusion XL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
- [FLUX](https://huggingface.co/black-forest-labs/FLUX.1-dev)
- [Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)

### Classic

Established Stable Diffusion and FLUX families, including their supported core variants.

- **Stable Diffusion:** [1.x (all variants), 2.1 Base and V, XL, 3.0 Medium, 3.5 Medium / Large / Large Turbo, and Stable Cascade Full / Lite](https://vladmandic.github.io/sdnext-docs/Model-Support/).
- **FLUX:** [FLUX.1 Dev, Schnell, Fill, Depth, Kontext-Dev and Krea; FLUX.2 Dev, Klein (4B / 9B) and Klein Base (4B / 9B); FLUX.3 Klein Base](https://vladmandic.github.io/sdnext-docs/Model-Support/).
- **Community:** [Illustrious](https://civitai.com/models?query=Illustrious) and [Pony](https://civitai.com/models?query=Pony%20Diffusion).

### Editing

Selected image-editing families from the reference catalog, including instruction-guided and multi-reference workflows.

- [FLUX.2 Klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) / [FLUX.3 Klein](https://huggingface.co/SD-Next/flux-3-image-klein-base)
- [Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
- [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- [FLUX.1 Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
- [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
- [BRIA FIBO-Edit / FIBO 2.0](https://huggingface.co/briaai/Fibo-Edit-1.5-base)
- [vivo BluePixel Turbo](https://huggingface.co/openvivo/BluePixel-Turbo)
- [JoyAI Image Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Plus-Diffusers)
- [HiDream-O1 Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image)
- [VIBE Image Edit](https://huggingface.co/vladmandic/VIBE-Image-Edit)

### Video

Popular open-weight, self-hosted video families in SD.Next's video registry.

- [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [WAN Video](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)
- [LTX Video](https://huggingface.co/Lightricks/LTX-2.5)
- [nVidia Cosmos](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World)
- [Hunyuan Video](https://huggingface.co/tencent/HunyuanVideo-1.5)

### Other

More supported model families; this selection is not exhaustive.

- [AuraFlow](https://huggingface.co/fal/AuraFlow-v0.3)
- [Chroma](https://huggingface.co/lodestones/Chroma1-HD)
- [CogView](https://huggingface.co/zai-org/CogView4-6B)
- [DeepFloyd IF](https://huggingface.co/DeepFloyd/IF-I-M-v1.0)
- [Hunyuan Image](https://huggingface.co/tencent/HunyuanImage-2.1)
- [Kandinsky](https://huggingface.co/kandinsky-community/kandinsky-3)
- [Lumina](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0)
- [PixArt](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS)
- [Sana](https://huggingface.co/Efficient-Large-Model/SANA1.5_1.6B_1024px)
- [OmniGen](https://huggingface.co/OmniGen2/OmniGen2)
- [F-Lite](https://huggingface.co/Freepik/F-Lite)
- [Playground AI](https://huggingface.co/playgroundai/playground-v2-256px-base)
- [HunyuanDiT](https://github.com/Tencent/HunyuanDiT)
- [Kolors](https://huggingface.co/Kwai-Kolors/Kolors)
- [Meissonic](https://github.com/viiika/Meissonic)
- [Microsoft Lens](https://huggingface.co/microsoft/Lens)
- [Photoroom PRX](https://huggingface.co/Photoroom/prx-1024-t2i-beta)
- [GLM-Image](https://huggingface.co/zai-org/GLM-Image)
- [ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image)
- [LongCat Image](https://huggingface.co/meituan-longcat/LongCat-Image)

## Supported Platforms and Hardware

SD.Next supports a range of hardware, with GPU acceleration and CPU-only execution. Supported platforms include:

- *nVidia* GPUs using **CUDA** libraries on both *Windows and Linux*  
- *AMD* GPUs using **ROCm** libraries on both *Linux and Windows*
- *AMD* GPUs on Windows using **ZLUDA** libraries
- *Intel Arc* GPUs using **OneAPI** with *IPEX XPU* libraries on both *Windows and Linux*  
- Any *CPU/GPU* or device compatible with **OpenVINO** libraries on both *Windows and Linux*  
- Any *GPU* with a **Vulkan** driver using [torchvulkan](https://github.com/zainsharief/torchvulkan) on both *Windows and Linux* (`--use-vulkan`)  
- *Apple Silicon* using built-in support in Torch with **MPS** optimizations

Plus **Docker** container recipes for: [CUDA, ROCm, Intel IPEX and OpenVINO](https://vladmandic.github.io/sdnext-docs/Docker/)

## Getting started

Follow the [installation guide](https://vladmandic.github.io/sdnext-docs/Installation/) for prerequisites and platform-specific setup. Once installed, follow the [Getting Started guide](https://vladmandic.github.io/sdnext-docs/Getting-Started/) to generate your first image. For advanced options, see [advanced installation](https://vladmandic.github.io/sdnext-docs/Advanced-Install/) and [command-line arguments](https://vladmandic.github.io/sdnext-docs/CLI-Arguments/). There is also an [installation walkthrough](https://www.youtube.com/watch?v=nWTnTyFTuAs).

> [!TIP]
> For platform-specific instructions, see:  
> [nVidia CUDA](https://vladmandic.github.io/sdnext-docs/nVidia/) | [AMD ROCm](https://vladmandic.github.io/sdnext-docs/AMD-ROCm/) | [Intel Arc XPU](https://vladmandic.github.io/sdnext-docs/Intel-ARC/) | [OpenVINO](https://vladmandic.github.io/sdnext-docs/OpenVINO/) | [ZLUDA](https://vladmandic.github.io/sdnext-docs/ZLUDA/) | [MacOS](https://vladmandic.github.io/sdnext-docs/MacOS-Python/) | [WSL](https://vladmandic.github.io/sdnext-docs/WSL/) | [Docker](https://vladmandic.github.io/sdnext-docs/Docker/)

### Quick start

> [!NOTE]
> First launch may take time while dependencies are installed  
> If you run into issues, see [troubleshooting](https://vladmandic.github.io/sdnext-docs/Troubleshooting/) and [debugging](https://vladmandic.github.io/sdnext-docs/Debug/).

**Windows**

```bat
git clone https://github.com/vladmandic/sdnext
cd sdnext
webui.bat
```

In PowerShell, run `.\webui.ps1` instead of `webui.bat`. These instructions assume Git and Python are installed. If you prefer not to manage them yourself, use the [SD.Next Launcher](https://github.com/vladmandic/sdnext-launcher/releases).

**Linux**

```bash
git clone https://github.com/vladmandic/sdnext
cd sdnext
./webui.sh
```

Assumes Git and Python are installed.

**macOS**

```bash
git clone https://github.com/vladmandic/sdnext
cd sdnext
export PYTHON=$(which python3.12)
./webui.sh
```

Assumes Git and Python are installed. Select a supported Python version; see the [macOS Python guide](https://vladmandic.github.io/sdnext-docs/MacOS-Python/).

**Launcher**

Download the latest `exe` from [SD.Next Launcher Releases](https://github.com/vladmandic/sdnext-launcher/releases) - And run it!  
> [!TIP]
> The All-in-One UI includes all necessary tools, so you don't need to install anything separately. See the [Launcher guide](https://vladmandic.github.io/sdnext-docs/Launcher/) for installation steps and system requirements.

## Community and Support

Start with the [documentation](https://vladmandic.github.io/sdnext-docs/). For feature history and release notes, see the [changelog](https://vladmandic.github.io/sdnext-docs/CHANGELOG/). For a side-by-side overview of image-generation apps, see the [app comparison](https://vladmandic.github.io/sdnext-docs/Compare/). Ask questions on [Discord](https://discord.gg/VjvR2tabEX) or [GitHub Discussions](https://github.com/vladmandic/sdnext/discussions); report bugs through [GitHub Issues](https://github.com/vladmandic/sdnext/issues).

## License

SD.Next is released under the [MIT License](https://github.com/vladmandic/sdnext/blob/master/LICENSE.txt). Models and other third-party assets are governed by their respective licenses and terms.

### Credits

SD.Next builds on the original codebase from [AUTOMATIC1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) and [HuggingFace Diffusers](https://github.com/huggingface/diffusers).

### Development and Contributing

See [Dev Home](https://vladmandic.github.io/sdnext-docs/Dev-Home/) for development and contribution guidelines.
