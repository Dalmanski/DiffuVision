# DiffuVision

> **Work in Progress (WIP)** — This application is not yet available as a standalone `.exe`.

DiffuVision is a desktop app for editing images with Stable Diffusion 1.5 inpainting. It finds the area to change from a text prompt, or you can mark it yourself, and only that area is regenerated.

## Features

* **Automatic masks** from a text prompt, using Grounding DINO, SAM 2.1, SegFormer, FASHN and Rembg
* **Manual masks** with click-to-select and a brush
* **Image detection** for class, age, gender and view, which can be added to your prompt
* **LoRA and embedding** support for SD 1.5
* **Real-ESRGAN** enhancement for the original or output image
* **Saving** as an image, a before/after comparison or a video effect
* **Pose Changer (WIP)**, which changes a person's pose and can send the result to DiffuVision

## Disclaimer

**Use DiffuVision responsibly.** The developer is not responsible for misuse of this software or for inappropriate, harmful, or unlawful content created with it. Users are responsible for complying with applicable laws, obtaining necessary permissions, and following the licenses of any third-party models or software.

## Setup

To run **DiffuVision**, execute the Python application using **Visual Studio Code** or your preferred terminal.

> **Hardware Recommendation:** An NVIDIA GPU with CUDA support is strongly recommended. CPU-only execution is untested, and click-to-select masking requires CUDA.

I tested DiffuVision on an **RTX 2050 with 4 GB VRAM and 16 GB RAM**.

### 1. Download the Project

Download and install Python 3.12:

https://www.python.org/downloads/windows/

During installation, enable:

```text
Add Python to PATH
```

Then open a new VS Code terminal:

```powershell
python --version
```

If needed:

```text
Ctrl+Shift+P → Python: Select Interpreter → Python 3.12
```

Clone or download this repository, then open the project folder in **Visual Studio Code**.

### Install the Python Dependencies

Open the **VS Code terminal** inside your DiffuVision project folder and run:

```powershell
py -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The extra index is needed because `requirements.txt` uses the CUDA 12.8 builds of PyTorch. `mediapipe` improves view detection; without it, the app falls back to CLIP.

## 2. Download the Required Models

Download the following inpainting model.

### DreamShaper 8 Inpainting

* **File:** `DreamShaper_8_INPAINTING.inpainting.safetensors`
* **Link:** https://huggingface.co/Lykon/DreamShaper/blob/main/DreamShaper_8_INPAINTING.inpainting.safetensors
* **Best for:** General-purpose use, including real-life and anime images.

## 3. Place the Models

After downloading the model, place it in:

```text
DiffuVision/model/
```

The folder structure should look similar to this:

```text
DiffuVision/
├── model/
│   └── DreamShaper_8_INPAINTING.inpainting.safetensors
├── app.py
└── ...
```

### Alternative: Use File Paths with a `.env` File

Instead of placing the models inside the `model` folder, you can specify their full file paths using a `.env` file.

DiffuVision loads `.env` from the project folder on startup. If it is missing or blank, the application creates it with default settings for appearance, configuration, models, and the optional `ENC` secret.

To configure model paths, edit the generated `.env` file or create one named:

```text
.env
```

Then add:

```env
SD_INPAINT_MODEL='["YOUR FULL PATH TO DreamShaper_8_INPAINTING.inpainting.safetensors"]'
```

Replace the placeholder path with the actual location of the model file on your computer.

## Add a LoRA Model (Optional)

The project supports SD 1.5 LoRA files through the `SD_15_LoRA_MODEL` setting in `.env`.

### Recommended LoRA

This is a good starting point for extra detail/style control:

* **Model:** Detail Tweaker
* **Link:** https://civitai.com/models/58390/detail-tweaker-lora-lora
* **Recommended usage:** Same as a normal inpainting LoRA; keep it lightweight and test one model at a time.

Download the LoRA file (`.safetensors` or `.bin`) and place it in a folder such as:

```text
DiffuVision/model/LoRA/
```

Example structure:

```text
DiffuVision/
├── model/
│   ├── DreamShaper_8_INPAINTING.inpainting.safetensors
│   └── LoRA/
│       └── detail_tweaker.safetensors
├── app.py
└── ...
```

Then add the LoRA path to your project `.env` file:

```env
SD_15_LoRA_MODEL='["model/LoRA/detail_tweaker.safetensors"]'
```

You can also use a full absolute Windows path:

```env
SD_15_LoRA_MODEL='["C:/Users/YourName/Downloads/detail_tweaker.safetensors"]'
```

> **Important:** The app reads LoRA paths from `SD_15_LoRA_MODEL` in `.env`. If you want the LoRA to load, make sure the file exists and the path is correct.

## Add SD 1.5 Embeddings (Optional but recommended to fix broken arms and hands)

Download [EasyNegative](https://civitai.com/models/7808/easynegative?modelVersionId=9208) and [negative_hand-neg](https://civitai.com/models/56519/negativehand-negative-embedding), then add their paths and trigger tokens to `.env`:

```env
SD_15_EMBEDDING='{"model/Embedding/easynegative.safetensors": "EasyNegative", "model/Embedding/negative_hand-neg.pt": "negative_hand"}'
```

The files must exist at the specified paths for the embeddings to load.

## 4. Download and Install SAM 2.1

Open the **VS Code terminal** inside your DiffuVision project folder and run these commands **one at a time**:

```powershell
git clone https://github.com/facebookresearch/sam2.git modules\sam2_repo
cd modules\sam2_repo
py -m pip install -e .
Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt" -OutFile "checkpoints\sam2.1_hiera_tiny.pt"
Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt" -OutFile "checkpoints\sam2.1_hiera_small.pt"
cd ..\..
```

These commands will:

1. Download the official SAM 2 repository.
2. Install SAM 2.
3. Download the **SAM 2.1 Hiera Tiny** model, used for automatic masks.
4. Download the **SAM 2.1 Hiera Small** model, used for click-to-select masks.
5. Return to the DiffuVision project folder.

Your project should look similar to this:

```text
DiffuVision/
├── modules/
│   ├── sam2_repo/
│   │   ├── checkpoints/
│   │   │   ├── sam2.1_hiera_small.pt
│   │   │   └── sam2.1_hiera_tiny.pt
│   │   ├── configs/
│   │   ├── sam2/
│   │   └── ...
│   └── ...
├── app.py
└── ...
```

> **Note:** The SAM 2.1 repository does not include the model weights when cloned. The two `Invoke-WebRequest` commands download them separately.

## 5. Run the Application

Open the project in **Visual Studio Code** and run:

```powershell
py app.py
```

The application may automatically download and install required components or model files when necessary, depending on the current project configuration.

The first run needs an internet connection and takes longer while the detection models download.

## Choosing What to Change

Set `seg_pos_prompt` in the JSON config to choose the area to regenerate, and `seg_neg_prompt` to choose areas to protect. Separate several items with commas.

| Prompt | What it selects |
| --- | --- |
| `@auto: clothes` | The whole outfit (default). Only `clothes` is supported. |
| `pants` | Any object you describe, found with Grounding DINO |
| `@fashn: [top, skirt, dress]` | Clothing and body parts, using FASHN |
| `@segformer_b2: [upper-clothes, pants]` | Clothing and body parts, using SegFormer |
| `@rembg: person` | The person. `background` also works. |

You can combine them, for example `pants, @fashn: [top, belt]`.

The buttons above the input image control the mask:

| Button | Action |
| --- | --- |
| **AUTO** | Create the mask again from the prompt |
| ✎ | Select areas by clicking |
| 🖌 | Paint the mask with a brush |
| 🗑 | Clear the mask |
| ◐ | Show only the mask in black and white |

## Pose Changer (WIP)

Pose Changer is a separate app that changes the pose of one person in a photo. Before using it, set `checkpoint_path` in `config/openpose/default.json` to your own SD 1.5 inpainting model. Then run:

```powershell
py WIP/pose_app.py
```

1. Upload a clear photo of one person.
2. Drag the skeleton joints into the new pose, then press **Apply**.
3. Press **Generate**.

### Send the Result to DiffuVision

Turn on **Send result to DiffuVision** to inpaint the new image right after the pose is generated, for example to change the outfit while keeping the new pose. DiffuVision opens automatically if it is not running. If it is already open, it unloads its model while Pose Changer works, to free up VRAM and RAM.

Both the pose result and the final image are saved in `output/pose_chain/`.

To use a different DiffuVision config, set `chain_config` in the Pose Changer config:

```json
"chain_to_app": true,
"chain_config": "config/sd/default.json"
```

The two apps communicate only on your computer, through port `47821`. If another program uses that port, set the `DIFFUVISION_CHAIN_PORT` Windows environment variable to another number. Setting it in `.env` has no effect.

## Notes & Updates

This project is actively under development and does not currently have a standalone executable (`.exe`).

* **Date Created:** September 1, 2026
* **Status:** Work in Progress (WIP)

## Models I Currently Use

### Models

* DreamShaper8
* lazymixRealAmateur
* realisticVisionV60B1

### LoRA

* [hourglassv01.safetensors](https://civitai.com/models/129130)
* [detail-tweaker-lora.safetensors](https://civitai.com/models/58390)
