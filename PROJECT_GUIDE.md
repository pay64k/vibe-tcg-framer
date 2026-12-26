# TCG Framer Project Guide

This is the maintained project reference. Update it when durable behavior, defaults, architecture, project settings, or development workflows change. Keep session dates and one-off debugging notes out.

## Purpose and platform

TCG Framer is a local PySide6 desktop application for removing card frames and text from PNG trading-card images. It uses the `pearsonkyle/tcg-frame-removal-klein4b` LoRA with the `black-forest-labs/FLUX.2-klein-base-4B` base model through Diffusers. The application does not upload source images or generated results.

Install on Windows 10/11 or Apple Silicon macOS 15+ using Python 3.11–3.13. Install PyTorch first, then the remaining dependencies. Use the CUDA 12.8 wheel on Windows; use the standard macOS wheel for Apple MPS:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python main.py
```

On Apple Silicon, create the environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate`, then install `torch` from PyPI followed by `requirements.txt`. With Just, `just run` creates `.venv` if needed, installs the platform-appropriate PyTorch build and app dependencies, then launches the app. `just init` only sets up the environment, while `just test` and `just check` use it. The Justfile defaults to Python 3.12 (`py -3.12` on Windows and `python3.12` elsewhere); set `PYTHON` to override the base interpreter within the supported Python 3.11–3.13 range. If `.venv` already exists with an unsupported Python version, Just reports that it must be removed and recreated before installation.

On Windows with CUDA available, model inference uses float16 weights, sequential CPU offloading, and tiled VAE operations to minimize VRAM use on GPUs with 6 GB, such as an RTX 2060. Sequential offloading can reduce inference speed. Apple Silicon uses the Metal MPS backend with float16 weights, tiled VAE operations, and component-level CPU offloading. Unsupported or unavailable GPU acceleration falls back to CPU float32. CPU inference is compute- and memory-intensive; 64 GB RAM is recommended. Model downloads require an internet connection and at least 20 GB of free disk space.

## Architecture

- `main.py`: QApplication setup and application entry point.
- `tcg_framer/ui.py`: PySide6 main window, PNG selection, editable prompt, original/output previews, progress bars, and PNG save dialog. Long operations run in `ModelWorker` QThreads; UI updates are delivered through Qt signals.
- `tcg_framer/model.py`: model identifiers, game-specific prompt defaults, image dimension alignment, Hugging Face downloads, platform-specific cache paths, and Diffusers CUDA/MPS/CPU inference.
- `requirements.txt`: Qt, imaging, Diffusers/Hugging Face, PEFT (required by Diffusers to load the adapter), and PyTorch dependencies. The README's install workflow explicitly selects the CPU-only PyTorch wheel.
- `tests/`: focused unit tests for non-UI model helpers.

The UI follows the dark charcoal, periwinkle, and pink visual direction of Prox Local while remaining an independent application with no runtime dependency on that project.

## Model files and download progress

Model snapshots are stored under `%LOCALAPPDATA%\TCGFramer\models` on Windows and `~/Library/Caches/TCGFramer/models` on macOS:

- `black-forest-labs\FLUX.2-klein-base-4B`
- `pearsonkyle\tcg-frame-removal-klein4b`

If `LOCALAPPDATA` is unavailable, the cache falls back to `~/.cache/tcg-framer/models`. The app offers a separate **Download model** action; inference also ensures both snapshots are downloaded before loading the pipeline. Only the Diffusers component files required by the pipeline and the LoRA weight are downloaded; the base repository's duplicate single-file checkpoint and example images are excluded. Complete local snapshots are reused without a Hugging Face API request, so subsequent inference works offline. Partial downloads remain in each snapshot's Hugging Face download cache and resume when downloading again. Hugging Face repository metadata supplies expected sizes for selected files on an initial or incomplete download, while a custom `tqdm` class aggregates byte-level download progress into the download progress bar. Its Qt progress callback is detached after each snapshot download so deferred tqdm cleanup cannot emit to a completed worker. Download or model-loading errors are shown to the user rather than treated as success. Python package downloads use pip's normal cache.

The base pipeline is loaded from the local snapshot with `local_files_only=True`. The LoRA file `lora_klein4b.safetensors` is applied through Diffusers and PEFT before inference. On MPS, image conditioning and VAE decoding are tiled at 512px, while model-level CPU offloading keeps only the active component on the accelerator. Each denoising step synchronizes before progress is reported; after the final step, hooks are removed and the transformer is offloaded before the latent output is decoded by the VAE on MPS. Denoising progress stops at 90%; 95% marks the start of tiled MPS decoding, and 100% means the result is ready. The CPU-only path uses float32 throughout. No token or authentication configuration is required for public model downloads.

## Inference and image behavior

The source is opened as RGB. Width and height are rounded down to multiples of 16, with a minimum dimension of 16 pixels, as directed by the model card. Quick sampling defaults to 5 steps, guidance scale 4.0, and seed 42; Quality uses 20 steps. Prompts default to the exact model-card examples for Magic: The Gathering, Pokémon, Yu-Gi-Oh!, and Digimon and remain user-editable. Quick uses fewer denoising steps at the same image resolution and may produce less detail. Choosing a custom step count switches the preset selector to Custom. The inference progress bar advances through the pipeline's denoising-step callback. Pipeline initialization is reported in the status label while the step bar remains at zero. Inference displays elapsed time from startup and estimates remaining time from measured progress after denoising begins; successful and failed runs display their total elapsed duration.

Original and generated images are displayed together. The generated image stays in memory until the user saves it as PNG; the default filename appends `_frameless` to the input's stem. Saving an output never overwrites the input by default.

## Tests and development

Run focused tests with:

```powershell
python -m unittest discover -s tests -v
```

Install the project's dependencies before running the GUI or model integration. Model downloads and full CPU inference are not part of the unit-test suite.

