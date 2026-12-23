from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import nodes
    from comfy_api.latest import ComfyExtension, io, ui
except ImportError:
    nodes = None
    ComfyExtension = io = ui = None


@unittest.skipIf(nodes is None, "ComfyUI runtime is not installed")
class RegistrationAndSchemaTests(unittest.TestCase):
    def test_entrypoint_registers_all_nodes(self):
        extension = asyncio.run(nodes.comfy_entrypoint())
        self.assertIsInstance(extension, ComfyExtension)
        self.assertEqual(
            asyncio.run(extension.get_node_list()),
            [nodes.Caramel2Loader, nodes.Caramel2Generate, nodes.Caramel2SaveWAV],
        )

    def test_schemas_validate_offline(self):
        expected_inputs = {
            nodes.Caramel2Loader: ["device", "compile_flow", "auto_download"],
            nodes.Caramel2Generate: [
                "model",
                "text",
                "voice",
                "tone",
                "schedule",
                "seed",
                "steps",
                "best_of",
                "master",
                "codec_condition",
            ],
            nodes.Caramel2SaveWAV: ["audio", "filename_prefix"],
        }
        for node_class, input_ids in expected_inputs.items():
            with self.subTest(node=node_class.__name__):
                schema = node_class.define_schema()
                schema.validate()
                schema.finalize()
                schema.validate()
                info = schema.get_v1_info(node_class)
                self.assertEqual(info.name, node_class.define_schema().node_id)
                self.assertEqual([item.id for item in schema.inputs], input_ids)
                self.assertFalse(schema.accept_all_inputs)

        loader_schema = nodes.Caramel2Loader.define_schema()
        auto_download = next(item for item in loader_schema.inputs if item.id == "auto_download")
        self.assertTrue(auto_download.optional)
        self.assertTrue(auto_download.default)
        self.assertEqual(loader_schema.outputs[0].get_io_type(), "CARAMEL2_MODEL")
        generate_schema = nodes.Caramel2Generate.define_schema()
        self.assertEqual(generate_schema.inputs[0].get_io_type(), "CARAMEL2_MODEL")
        self.assertEqual(generate_schema.outputs[0].get_io_type(), "AUDIO")
        save_schema = nodes.Caramel2SaveWAV.define_schema()
        self.assertTrue(save_schema.is_output_node)
        self.assertEqual(save_schema.outputs, [])


@unittest.skipIf(nodes is None, "ComfyUI runtime is not installed")
class LoaderTests(unittest.TestCase):
    @staticmethod
    def _make_model_files(models_root: Path) -> Path:
        directory = models_root / "caramel2"
        directory.mkdir(parents=True)
        for name in nodes.MODEL_FILES:
            (directory / name).write_bytes(b"test")
        return directory

    def test_loader_constructs_engine_with_selected_cuda_device(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_root = Path(temporary)
            directory = self._make_model_files(models_root)
            engine = mock.Mock()
            engine_class = mock.Mock(return_value=engine)
            selected_device = torch.device("cuda:0")
            with (
                mock.patch.object(nodes.folder_paths, "models_dir", str(models_root)),
                mock.patch.object(nodes, "_engine_class", return_value=engine_class) as import_engine,
                mock.patch.object(
                    nodes.comfy.model_management,
                    "get_torch_device",
                    return_value=selected_device,
                ) as get_device,
            ):
                output = nodes.Caramel2Loader.execute("cuda")
            import_engine.assert_called_once_with()
            get_device.assert_called_once_with()
            engine_class.assert_called_once_with(weights_dir=directory, device=selected_device, compile_flow=False)
            self.assertEqual(output.result, (engine,))

    def test_loader_forwards_compile_flow_option(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_root = Path(temporary)
            directory = self._make_model_files(models_root)
            engine_class = mock.Mock()
            with (
                mock.patch.object(nodes.folder_paths, "models_dir", str(models_root)),
                mock.patch.object(nodes, "_engine_class", return_value=engine_class),
                mock.patch.object(nodes.comfy.model_management, "get_torch_device", return_value="cpu"),
            ):
                nodes.Caramel2Loader.execute("cuda", compile_flow=True)
            engine_class.assert_called_once_with(weights_dir=directory, device="cpu", compile_flow=True)

    def test_loader_cpu_does_not_probe_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_root = Path(temporary)
            directory = self._make_model_files(models_root)
            engine_class = mock.Mock()
            with (
                mock.patch.object(nodes.folder_paths, "models_dir", str(models_root)),
                mock.patch.object(nodes, "_engine_class", return_value=engine_class),
                mock.patch.object(nodes.comfy.model_management, "get_torch_device") as get_device,
            ):
                nodes.Caramel2Loader.execute("cpu")
            get_device.assert_not_called()
            engine_class.assert_called_once_with(weights_dir=directory, device="cpu", compile_flow=False)

    def test_loader_reports_missing_directory_without_importing_engine(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (
                mock.patch.object(nodes.folder_paths, "models_dir", temporary),
                mock.patch.object(nodes, "_engine_class") as import_engine,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "models/caramel2"):
                    nodes.Caramel2Loader.execute("cpu", auto_download=False)
            import_engine.assert_not_called()

    def test_loader_reports_each_missing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_root = Path(temporary)
            directory = models_root / "caramel2"
            directory.mkdir()
            for name in nodes.MODEL_FILES[:-1]:
                (directory / name).write_bytes(b"test")
            with (
                mock.patch.object(nodes.folder_paths, "models_dir", str(models_root)),
                mock.patch.object(nodes, "_engine_class") as import_engine,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "voices.safetensors"):
                    nodes.Caramel2Loader.execute("cpu", auto_download=False)
            import_engine.assert_not_called()

    def test_loader_complete_model_does_not_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_root = Path(temporary)
            self._make_model_files(models_root)
            with (
                mock.patch.object(nodes.folder_paths, "models_dir", str(models_root)),
                mock.patch.object(nodes, "_download_model_files") as download,
                mock.patch.object(nodes, "_engine_class") as import_engine,
            ):
                nodes.Caramel2Loader.execute("cpu")
            download.assert_not_called()
            import_engine.assert_called_once_with()

    def test_loader_auto_downloads_only_missing_or_empty_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_root = Path(temporary)
            directory = models_root / "caramel2"
            directory.mkdir()
            for name in nodes.MODEL_FILES[:2]:
                (directory / name).write_bytes(b"test")
            (directory / nodes.MODEL_FILES[2]).write_bytes(b"")
            engine_class = mock.Mock()

            def fake_download(*, repo_id, filename, revision, local_dir):
                self.assertEqual(repo_id, nodes.MODEL_REPOSITORY)
                self.assertEqual(revision, nodes.MODEL_REVISION)
                self.assertEqual(local_dir, str(directory))
                target = directory / filename
                target.write_bytes(b"downloaded")
                return str(target)

            with (
                mock.patch.object(nodes.folder_paths, "models_dir", str(models_root)),
                mock.patch.object(nodes, "_engine_class", return_value=engine_class),
                mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_download) as download,
            ):
                nodes.Caramel2Loader.execute("cpu")
            self.assertEqual(
                [call.kwargs["filename"] for call in download.call_args_list],
                list(nodes.MODEL_FILES[2:]),
            )
            engine_class.assert_called_once_with(weights_dir=directory, device="cpu", compile_flow=False)

    def test_loader_download_failure_is_actionable(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_root = Path(temporary)
            with (
                mock.patch.object(nodes.folder_paths, "models_dir", str(models_root)),
                mock.patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")),
                mock.patch.object(nodes, "_engine_class") as import_engine,
            ):
                with self.assertRaisesRegex(RuntimeError, "config.json.*auto_download"):
                    nodes.Caramel2Loader.execute("cpu")
            import_engine.assert_not_called()


@unittest.skipIf(nodes is None, "ComfyUI runtime is not installed")
class GenerateTests(unittest.TestCase):
    def test_generate_forwards_every_input_and_converts_audio(self):
        engine = mock.Mock()
        engine.synthesize.return_value = (
            np.array([0.0, 0.25, -0.25], dtype=np.float64),
            {"best_candidate": 0},
        )
        arguments = {
            "model": engine,
            "text": "Hello Caramel",
            "voice": "caramel-2-male",
            "tone": "happy",
            "schedule": "flat125",
            "seed": 123,
            "steps": 7,
            "best_of": 2,
            "master": False,
            "codec_condition": False,
        }
        output = nodes.Caramel2Generate.execute(**arguments)
        engine.synthesize.assert_called_once_with(
            text="Hello Caramel",
            voice="caramel-2-male",
            seed=123,
            steps=7,
            style="happy",
            schedule="flat125",
            best_of=2,
            master=False,
            codec_condition=False,
        )
        audio = output.result[0]
        self.assertEqual(audio["sample_rate"], 48000)
        self.assertEqual(audio["waveform"].shape, (1, 1, 3))
        self.assertEqual(audio["waveform"].dtype, torch.float32)
        self.assertEqual(audio["waveform"].device.type, "cpu")
        np.testing.assert_allclose(
            audio["waveform"].numpy().reshape(-1), [0.0, 0.25, -0.25]
        )

    def test_generate_rejects_empty_nonfinite_and_nonmono_audio(self):
        engine = mock.Mock()
        invalid_waveforms = (
            None,
            np.array([], dtype=np.float32),
            np.array([np.nan], dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
        )
        for waveform in invalid_waveforms:
            with self.subTest(shape=None if waveform is None else waveform.shape):
                engine.synthesize.return_value = (waveform, {})
                with self.assertRaises(ValueError):
                    nodes.Caramel2Generate.execute(
                        model=engine,
                        text="Hello",
                        voice="caramel-2-female",
                        tone="normal",
                        schedule="cosine125_180",
                        seed=697,
                        steps=2,
                        best_of=1,
                        master=False,
                        codec_condition=False,
                    )


@unittest.skipIf(nodes is None, "ComfyUI runtime is not installed")
class SaveWAVTests(unittest.TestCase):
    @staticmethod
    def _audio() -> dict:
        return {
            "waveform": torch.tensor([[[0.0, 0.25, -0.25, 0.5]]], dtype=torch.float32),
            "sample_rate": 48000,
        }

    def test_save_wav_writes_pcm24_and_returns_saved_audios(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "output"
            output_dir.mkdir()
            with mock.patch.object(nodes.folder_paths, "get_output_directory", return_value=str(output_dir)):
                output = nodes.Caramel2SaveWAV.execute(self._audio(), "audio/test")
            files = list((output_dir / "audio").glob("*.wav"))
            self.assertEqual(len(files), 1)
            info = sf.info(str(files[0]))
            self.assertEqual(info.subtype, "PCM_24")
            self.assertEqual(info.samplerate, 48000)
            self.assertEqual(info.channels, 1)
            self.assertEqual(info.frames, 4)
            self.assertIsInstance(output.ui, ui.SavedAudios)
            payload = output.ui.as_dict()
            self.assertEqual(len(payload["audio"]), 1)
            self.assertEqual(payload["audio"][0].filename, files[0].name)
            self.assertEqual(payload["audio"][0].subfolder, "audio")
            self.assertEqual(payload["audio"][0].type, io.FolderType.output)
            self.assertIsNone(output.result)

    def test_save_wav_rejects_path_escape_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "output"
            output_dir.mkdir()
            outside_dir = Path(temporary) / "outside"
            outside_dir.mkdir()
            with (
                mock.patch.object(nodes.folder_paths, "get_output_directory", return_value=str(output_dir)),
                mock.patch.object(
                    nodes.folder_paths,
                    "get_save_image_path",
                    return_value=(str(outside_dir), "escape", 1, "../outside", "../escape"),
                ),
                mock.patch.object(nodes.sf, "write") as write,
            ):
                with self.assertRaisesRegex(ValueError, "outside"):
                    nodes.Caramel2SaveWAV.execute(self._audio(), "../escape")
            write.assert_not_called()

    def test_save_wav_rejects_unsafe_filename(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "output"
            output_dir.mkdir()
            with (
                mock.patch.object(nodes.folder_paths, "get_output_directory", return_value=str(output_dir)),
                mock.patch.object(
                    nodes.folder_paths,
                    "get_save_image_path",
                    return_value=(str(output_dir), "../escape", 1, "..", "../escape"),
                ),
                mock.patch.object(nodes.sf, "write") as write,
            ):
                with self.assertRaisesRegex(ValueError, "unsafe filename"):
                    nodes.Caramel2SaveWAV.execute(self._audio(), "../escape")
            write.assert_not_called()

    def test_save_wav_rejects_invalid_audio(self):
        invalid_audio = (
            None,
            {"waveform": torch.zeros(1, 1, 0), "sample_rate": 48000},
            {"waveform": torch.tensor([[[float("nan")]]]), "sample_rate": 48000},
            {"waveform": torch.zeros(1, 1, 2), "sample_rate": 0},
            {"waveform": torch.zeros(1, 1, 2, dtype=torch.int16), "sample_rate": 48000},
        )
        with mock.patch.object(nodes.sf, "write") as write:
            for audio in invalid_audio:
                with self.subTest(audio=audio):
                    with self.assertRaises(ValueError):
                        nodes.Caramel2SaveWAV.execute(audio, "audio/test")
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
