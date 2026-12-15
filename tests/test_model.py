import unittest
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tcg_framer.model import (
    BASE_MODEL_PATTERNS,
    GAME_PROMPTS,
    LORA_FILENAME,
    LORA_MODEL_PATTERNS,
    REQUIRED_BASE_FILES,
    _DownloadTqdm,
    _matches_pattern,
    _select_device_and_dtype,
    download_models,
    inference_dimensions,
    model_directories,
)


class InferenceDimensionsTests(unittest.TestCase):
    def test_rounds_down_to_a_multiple_of_sixteen(self):
        self.assertEqual(inference_dimensions(847, 1183), (832, 1168))

    def test_small_positive_images_keep_the_minimum_supported_size(self):
        self.assertEqual(inference_dimensions(7, 15), (16, 16))

    def test_rejects_non_positive_dimensions(self):
        with self.assertRaises(ValueError):
            inference_dimensions(0, 100)


class InferenceDeviceTests(unittest.TestCase):
    def test_selects_mps_with_float16_when_mps_is_available(self):
        torch_stub = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            float16="float16",
            float32="float32",
        )

        self.assertEqual(_select_device_and_dtype(torch_stub), ("mps", "float16"))

    def test_falls_back_to_cpu_float32_when_mps_is_unavailable(self):
        torch_stub = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
            float16="float16",
            float32="float32",
        )

        self.assertEqual(_select_device_and_dtype(torch_stub), ("cpu", "float32"))


class PromptDefaultsTests(unittest.TestCase):
    def test_has_one_prompt_for_each_supported_game(self):
        self.assertEqual(
            set(GAME_PROMPTS),
            {"Magic: The Gathering", "Pokémon", "Yu-Gi-Oh!", "Digimon"},
        )
        self.assertTrue(all(prompt.endswith("existing artwork.") for prompt in GAME_PROMPTS.values()))


class DownloadPatternTests(unittest.TestCase):
    def test_base_download_selects_diffusers_components_not_duplicate_checkpoint(self):
        self.assertTrue(
            any(
                _matches_pattern("transformer/diffusion_pytorch_model.safetensors", pattern)
                for pattern in BASE_MODEL_PATTERNS
            )
        )
        self.assertFalse(
            any(
                _matches_pattern("flux-2-klein-base-4b.safetensors", pattern)
                for pattern in BASE_MODEL_PATTERNS
            )
        )

    def test_adapter_download_contains_only_the_lora_weight(self):
        self.assertEqual(LORA_MODEL_PATTERNS, [LORA_FILENAME])
        self.assertTrue(_matches_pattern(LORA_FILENAME, LORA_MODEL_PATTERNS[0]))
        self.assertFalse(_matches_pattern("README.md", LORA_MODEL_PATTERNS[0]))


class DownloadProgressLifetimeTests(unittest.TestCase):
    def test_detaching_callback_makes_late_tqdm_close_safe(self):
        class FakeTqdm:
            def __init__(self, *args, **kwargs):
                self.n = kwargs.get("initial", 0)
                self.total = kwargs.get("total")

            def update(self, amount=1):
                self.n += amount

            def close(self):
                pass

        fake_tqdm_module = types.ModuleType("tqdm")
        fake_tqdm_module.__path__ = []
        fake_auto_module = types.ModuleType("tqdm.auto")
        fake_auto_module.tqdm = FakeTqdm
        progress_values = []

        with patch.dict(
            sys.modules,
            {"tqdm": fake_tqdm_module, "tqdm.auto": fake_auto_module},
        ):
            progress_bar_type = _DownloadTqdm.create(progress_values.append, 0, 10)
            progress_bar = progress_bar_type(total=10, unit="B", desc="Downloading bytes")
            progress_bar.update(4)
            progress_bar_type.detach_callback()

            progress_bar.close()

        self.assertEqual(progress_values, [0, 40])


class ModelCacheTests(unittest.TestCase):
    def test_complete_cache_skips_hugging_face_and_reports_done(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            base_dir, lora_dir = model_directories(Path(temporary_directory))
            for relative_path in REQUIRED_BASE_FILES:
                cached_file = base_dir / relative_path
                cached_file.parent.mkdir(parents=True, exist_ok=True)
                cached_file.touch()
            lora_dir.mkdir(parents=True)
            (lora_dir / LORA_FILENAME).touch()
            progress_values = []
            status_messages = []

            download_models(
                progress_values.append,
                status_messages.append,
                Path(temporary_directory),
            )

        self.assertEqual(progress_values, [100])
        self.assertEqual(status_messages, ["Model files are already cached locally."])


if __name__ == "__main__":
    unittest.main()
