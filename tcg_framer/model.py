from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Callable


BASE_MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"
LORA_MODEL_ID = "pearsonkyle/tcg-frame-removal-klein4b"
LORA_FILENAME = "lora_klein4b.safetensors"
BASE_MODEL_PATTERNS = [
    "model_index.json",
    "scheduler/**",
    "text_encoder/**",
    "tokenizer/**",
    "transformer/**",
    "vae/**",
]
LORA_MODEL_PATTERNS = [LORA_FILENAME]
REQUIRED_BASE_FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "tokenizer/tokenizer.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)

GAME_PROMPTS = {
    "Magic: The Gathering": (
        "Remove the title, mana cost, type line, rules text box, power and toughness, "
        "and set symbol. Paint over those areas with a natural continuation of the "
        "existing artwork."
    ),
    "Pokémon": (
        "Remove the card name, HP, energy type icons, attack names and damage, weakness, "
        "resistance, retreat cost, set number, and illustrator credit. Paint over those "
        "areas with a natural continuation of the existing artwork."
    ),
    "Yu-Gi-Oh!": (
        "Remove the card name, attribute icon, level stars, card type line, ATK and DEF "
        "values, effect text box, and outer card border frame. Paint over those areas "
        "with a natural continuation of the existing artwork."
    ),
    "Digimon": (
        "Remove the card name, level indicator, attribute icon, type bar, DP value, play "
        "cost, digivolve costs, effect text box, and card border. Paint over those areas "
        "with a natural continuation of the existing artwork."
    ),
}


def inference_dimensions(width: int, height: int) -> tuple[int, int]:
    """Round image dimensions down to the model's required multiple of 16."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    return max(16, width // 16 * 16), max(16, height // 16 * 16)


def _require_supported_python(version: tuple[int, int] | None = None) -> None:
    current_version = version if version is not None else sys.version_info[:2]
    if not (3, 11) <= current_version <= (3, 13):
        raise RuntimeError(
            f"TCG Framer supports Python 3.11–3.13; this environment uses "
            f"Python {current_version[0]}.{current_version[1]}. "
            "Remove the existing .venv directory and run `just init` to recreate it "
            "with a supported Python version."
        )


def model_cache_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "TCGFramer" / "models"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "TCGFramer" / "models"
    return Path.home() / ".cache" / "tcg-framer" / "models"


def model_directories(cache_root: Path | None = None) -> tuple[Path, Path]:
    root = cache_root or model_cache_root()
    return root / BASE_MODEL_ID, root / LORA_MODEL_ID


def models_are_downloaded(cache_root: Path | None = None) -> bool:
    base_dir, lora_dir = model_directories(cache_root)
    return all((base_dir / relative_path).is_file() for relative_path in REQUIRED_BASE_FILES) and (
        lora_dir / LORA_FILENAME
    ).is_file()


class _DownloadTqdm:
    """Build a tqdm subclass lazily so model management has no import-time Hub dependency."""

    @staticmethod
    def create(progress_callback: Callable[[int], None], initial_bytes: int, total_bytes: int):
        from tqdm.auto import tqdm

        class HubProgressBar(tqdm):
            _callback = progress_callback
            _initial_bytes = initial_bytes
            _total_bytes = max(1, total_bytes)
            _lock = threading.Lock()
            _active: dict[int, int] = {}

            def __init__(self, *args, **kwargs):
                self._progress_closed = False
                self._tracks_bytes = (
                    kwargs.get("unit") == "B" and kwargs.get("desc") == "Downloading bytes"
                )
                super().__init__(*args, **kwargs)
                if self._tracks_bytes:
                    with self._lock:
                        self._active[id(self)] = int(self.n)
                    self._report()

            @classmethod
            def _report(cls):
                callback = cls._callback
                if callback is None:
                    return
                with cls._lock:
                    current = cls._initial_bytes + sum(cls._active.values())
                callback(min(100, int(current * 100 / cls._total_bytes)))

            @classmethod
            def detach_callback(cls):
                with cls._lock:
                    cls._callback = None
                    cls._active.clear()

            def update(self, n=1):
                result = super().update(n)
                if self._tracks_bytes:
                    with self._lock:
                        self._active[id(self)] = int(self.n)
                    self._report()
                return result

            def close(self):
                if self._tracks_bytes and not self._progress_closed:
                    self._progress_closed = True
                    if type(self)._callback is not None:
                        with self._lock:
                            self._active[id(self)] = int(self.n)
                        self._report()
                super().close()

        return HubProgressBar


def download_models(
    progress_callback: Callable[[int], None],
    status_callback: Callable[[str], None],
    cache_root: Path | None = None,
) -> None:
    root = cache_root or model_cache_root()
    if models_are_downloaded(root):
        status_callback("Model files are already cached locally.")
        progress_callback(100)
        return

    from huggingface_hub import HfApi, snapshot_download

    base_dir, lora_dir = model_directories(root)
    api = HfApi()
    repositories = (
        (BASE_MODEL_ID, base_dir, BASE_MODEL_PATTERNS),
        (LORA_MODEL_ID, lora_dir, LORA_MODEL_PATTERNS),
    )
    repo_sizes: list[int] = []
    for repo_id, _, patterns in repositories:
        status_callback(f"Checking files for {repo_id}…")
        info = api.model_info(repo_id, files_metadata=True)
        size = sum(
            getattr(file, "size", 0) or 0
            for file in info.siblings
            if any(_matches_pattern(file.rfilename, pattern) for pattern in patterns)
        )
        if size <= 0:
            raise RuntimeError(f"Hugging Face did not report file sizes for {repo_id}.")
        repo_sizes.append(size)

    total_size = sum(repo_sizes)
    completed_size = 0
    progress_callback(0)
    for (repo_id, local_dir, patterns), repo_size in zip(repositories, repo_sizes):
        status_callback(f"Downloading {repo_id}…")
        tqdm_class = _DownloadTqdm.create(progress_callback, completed_size, total_size)
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(local_dir),
                allow_patterns=patterns,
                tqdm_class=tqdm_class,
            )
        finally:
            tqdm_class.detach_callback()
        completed_size += repo_size
        progress_callback(min(100, int(completed_size * 100 / total_size)))
    progress_callback(100)


def _matches_pattern(file_path: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        return file_path.startswith(pattern[:-2])
    return file_path == pattern


def _select_device_and_dtype(torch_module) -> tuple[str, object]:
    cuda = getattr(torch_module, "cuda", None)
    if cuda is not None and cuda.is_available():
        return "cuda", torch_module.float16
    mps = getattr(torch_module.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps", torch_module.float16
    return "cpu", torch_module.float32


def _enable_cuda_memory_optimizations(pipeline) -> None:
    pipeline.vae.enable_tiling()
    pipeline.enable_sequential_cpu_offload(device="cuda")


def _enable_mps_memory_optimizations(pipeline) -> None:
    pipeline.vae.enable_tiling()
    # The default 1024px tile threshold does not activate for 1024px inputs.
    pipeline.vae.tile_sample_min_size //= 2
    pipeline.vae.tile_latent_min_size //= 2
    # This image-to-image pipeline encodes with the VAE before denoising.
    pipeline.model_cpu_offload_seq = "text_encoder->vae->transformer"
    pipeline.enable_model_cpu_offload(device="mps")


def _decode_latents_on_mps(
    pipeline,
    latents,
    torch_module,
    progress_callback: Callable[[int], None],
    status_callback: Callable[[str], None],
):
    pipeline.remove_all_hooks()
    pipeline.to(device="cpu", silence_dtype_warnings=True)
    torch_module.mps.empty_cache()
    pipeline.vae.to(device="mps", dtype=torch_module.float16)
    pipeline.vae.use_tiling = True
    status_callback("Decoding generated image on Apple MPS…")
    progress_callback(95)
    with torch_module.inference_mode():
        decoded = pipeline.vae.decode(latents, return_dict=False)[0]
        return pipeline.image_processor.postprocess(decoded, output_type="pil")[0]


def _make_step_callback(
    torch_module,
    device: str,
    steps: int,
    progress_callback: Callable[[int], None],
    status_callback: Callable[[str], None],
):
    def report_step(pipeline, step_index, _timestep, callback_kwargs):
        if device == "cuda":
            torch_module.cuda.synchronize()
        if device == "mps":
            torch_module.mps.synchronize()
            if step_index + 1 == steps:
                pipeline.remove_all_hooks()
        progress_callback(int((step_index + 1) * 90 / steps))
        if step_index + 1 == steps:
            status_callback("Preparing generated image…")
        return callback_kwargs

    return report_step


def run_inference(
    image_path: Path,
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int,
    progress_callback: Callable[[int], None],
    status_callback: Callable[[str], None],
    cache_root: Path | None = None,
):
    _require_supported_python()
    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    import torch
    from diffusers import Flux2KleinPipeline
    from PIL import Image

    if not prompt.strip():
        raise ValueError("Enter an edit prompt before starting inference.")
    if not models_are_downloaded(cache_root):
        download_models(progress_callback, status_callback, cache_root)

    device, dtype = _select_device_and_dtype(torch)
    if device == "cuda":
        device_name = "NVIDIA CUDA"
    elif device == "mps":
        device_name = "Apple MPS"
    else:
        device_name = "CPU"
    base_dir, lora_dir = model_directories(cache_root)
    status_callback(f"Loading FLUX.2 Klein and the frame-removal adapter for {device_name}…")
    progress_callback(0)
    pipeline = Flux2KleinPipeline.from_pretrained(
        str(base_dir),
        torch_dtype=dtype,
        local_files_only=True,
    )
    pipeline.load_lora_weights(str(lora_dir), weight_name=LORA_FILENAME)
    if device == "cuda":
        _enable_cuda_memory_optimizations(pipeline)
    elif device == "mps":
        _enable_mps_memory_optimizations(pipeline)
    else:
        pipeline.to(device)

    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")
    width, height = inference_dimensions(*image.size)

    report_step = _make_step_callback(
        torch,
        device,
        steps,
        progress_callback,
        status_callback,
    )
    status_callback(f"Running {device_name} inference…")
    pipeline_output = pipeline(
        image=[image],
        prompt=prompt.strip(),
        guidance_scale=guidance_scale,
        num_inference_steps=steps,
        height=height,
        width=width,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        callback_on_step_end=report_step,
        output_type="latent" if device == "mps" else "pil",
    )
    if device == "mps":
        status_callback("Finishing Apple MPS inference…")
        result = _decode_latents_on_mps(
            pipeline,
            pipeline_output.images,
            torch,
            progress_callback,
            status_callback,
        )
    else:
        result = pipeline_output.images[0]
    del pipeline
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    progress_callback(100)
    return result
