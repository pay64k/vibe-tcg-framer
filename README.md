# TCG Framer

TCG Framer is a local desktop app for removing the frame, text, and interface elements from trading-card images. It uses the [TCG Frame Removal LoRA](https://huggingface.co/pearsonkyle/tcg-frame-removal-klein4b) with the FLUX.2 Klein 4B base model. Pick a PNG, choose or edit an instruction, run inference, compare the original and result side by side, and save the output as a PNG.

Model files and inference stay on your computer. The first download includes the FLUX.2 Klein base model and LoRA and can be several gigabytes. The app shows download progress, then step-by-step inference progress with elapsed time and an estimated time remaining; completed runs show their total duration.

## Requirements

- Windows 10/11 or Apple Silicon Mac with macOS 15+, Python 3.11–3.13, and an internet connection for the first model download.
- Windows NVIDIA GPUs use PyTorch CUDA with float16 model weights, sequential CPU offloading, and tiled VAE decoding. This minimizes VRAM use on GPUs with 6 GB, such as an RTX 2060, at the cost of slower inference. Apple Silicon uses the PyTorch MPS backend. Unsupported or unavailable GPUs fall back to CPU float32, which can be very slow; **64 GB of system RAM is recommended** for CPU inference.
- Keep at least **20 GB of free disk space** for the selected Diffusers model files and adapter, in addition to Python packages.

## Install and run

### Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python main.py
```

### Apple Silicon macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
python main.py
```

The standard PyTorch macOS wheel includes MPS support. With [Just](https://just.systems/) installed, `just run` creates `.venv`, installs the platform-appropriate PyTorch build and app dependencies, then launches the app. You can run `just init` to set up the environment without launching; `just test` and `just check` use that environment. The `PYTHON` environment variable can select another Python 3.11–3.13 interpreter; by default, Just uses Python 3.12 (`py -3.12` on Windows and `python3.12` elsewhere).

If an existing `.venv` was created with an unsupported Python version or PyTorch fails to load, remove `.venv` and run `just init` again. On Windows, Just defaults to Python 3.12 and installs the CUDA 12.8 PyTorch wheel.

In the app, choose **Download model** to fetch model files ahead of time, or choose an image and start inference to download them as needed. Model snapshots are kept under `%LOCALAPPDATA%\TCGFramer\models` on Windows and `~/Library/Caches/TCGFramer/models` on macOS; once complete, subsequent downloads and inference reuse the local files without contacting Hugging Face. Partial downloads remain in the Hugging Face cache and can resume. Python packages installed with pip use pip's normal package cache. Choose **Save result** after inference to write a PNG.

The prompt selector includes the game-specific instructions shown on the model card. These are editable. **Quick · 5 steps** and guidance 4.0 are the starting defaults; use **Quality · 20 steps** for more detail at the same image resolution.

PEFT is included in the requirements because Diffusers uses it to load the LoRA adapter.

## Project layout

- `main.py` starts the Qt desktop application.
- `tcg_framer/ui.py` contains the side-by-side image editor and progress UI.
- `tcg_framer/model.py` contains Hugging Face model downloads and CUDA/MPS/CPU inference.
- `tests/` contains focused unit tests.

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for implementation details, model caching, and development notes.
