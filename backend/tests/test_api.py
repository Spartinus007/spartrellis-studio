import unittest
import asyncio
import ctypes
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from fastapi import BackgroundTasks, HTTPException
from PIL import Image

from fastapi.testclient import TestClient

from backend.app.main import Artifact, JobRequest, JobState, _execute_job, _store_refined_model, app, create_job, download_model, downloads, jobs
from backend.app import native, vulkan
from backend import bootstrap
from backend.workers import trellis2_fp8_worker


client = TestClient(app)


class ApiTests(unittest.TestCase):
    def test_health_and_capabilities(self):
        self.assertEqual(client.get("/api/health").json()["status"], "ok")
        payload = client.get("/api/system/capabilities").json()
        self.assertIn("gpu", payload)
        self.assertEqual(payload["gpu"]["model_variant"], "C++ Generate + TRELLIS.2 FP8 Refine")

    def test_refined_models_are_archived_and_listed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts_dir = root / "artifacts"
            models_dir = root / "models"
            artifacts_dir.mkdir()
            source_path = root / "refined.glb"
            source_path.write_bytes(b"refined glb data")
            artifact_id = "1234567890abcdef1234567890abcdef"
            artifact = Artifact(
                id=artifact_id,
                name="Character - Refined.glb",
                kind="glb",
                path=str(source_path),
                size_bytes=source_path.stat().st_size,
                created_at=123.0,
                metadata={"model_details": {"triangles": 2345}},
            )

            with patch("backend.app.main.ARTIFACTS", artifacts_dir), patch("backend.app.main.MODELS_DIR", models_dir):
                _store_refined_model(artifact, "Character.glb")
                response = client.get("/api/models")

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["directory"], str(models_dir.resolve()))
            self.assertEqual(len(payload["models"]), 1)
            model = payload["models"][0]
            self.assertEqual(model["id"], artifact_id)
            self.assertEqual(model["name"], "Character - Refined")
            self.assertEqual(model["file_name"], f"Character__{artifact_id}.glb")
            self.assertEqual(model["size_bytes"], len(b"refined glb data"))
            self.assertEqual(model["triangles"], 2345)
            self.assertEqual((models_dir / model["file_name"]).read_bytes(), source_path.read_bytes())


    def test_trellis_cpp_requires_geometry_ggufs_only(self):
        files = {path.name for path in native.trellis_model_files()}
        self.assertEqual(files, {"birefnet.gguf", "dinov3.gguf", "shape_dec.gguf", "shape_flow_512.gguf", "shape_flow_1024.gguf", "ss_dec.gguf", "ss_flow.gguf"})

    def test_trellis_downloader_matches_standalone_runtime(self):
        downloaded = {local for _, _, local in bootstrap.trellis_gguf_manifest()}
        required = {path.name for path in native.trellis_model_files()}
        self.assertEqual(downloaded, required)

    def test_trellis_downloader_accepts_vulkan_without_nvidia(self):
        with TemporaryDirectory() as directory:
            model_root = Path(directory)

            def create_models(root):
                for _, _, name in bootstrap.trellis_gguf_manifest():
                    (root / name).write_bytes(b"model")

            with patch.object(bootstrap, "install_vulkan_runtime") as install, \
                 patch.object(native, "trellis_model_dir", return_value=model_root), \
                 patch.object(bootstrap, "download_model_files", side_effect=create_models):
                bootstrap.download_trellis()
            install.assert_called_once()
            self.assertEqual(len(list(model_root.iterdir())), 7)

    def test_vulkan_multiview_download_reuses_geometry_and_adds_texture_models(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("birefnet.gguf", "dinov3.gguf", "shape_dec.gguf", "shape_flow_512.gguf",
                         "shape_flow_1024.gguf", "ss_dec.gguf", "ss_flow.gguf"):
                (root / name).write_bytes(b"geometry")

            def create_models(model_root, manifest):
                for _, _, name in manifest:
                    path = model_root / name
                    if not path.exists():
                        path.write_bytes(b"texture")

            with patch.object(bootstrap, "install_vulkan_multiview_runtime") as install, \
                 patch.object(native, "trellis_model_dir", return_value=root), \
                 patch.object(bootstrap, "download_model_files", side_effect=create_models):
                bootstrap.download_trellis_multiview()
            install.assert_called_once()
            self.assertEqual(len(list(root.iterdir())), 10)
            self.assertEqual((root / "ss_flow.gguf").read_bytes(), b"geometry")
            self.assertEqual((root / "tex_dec.gguf").read_bytes(), b"texture")

    def test_vulkan_multiview_requires_every_texture_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(native, "trellis_model_dir", return_value=root):
                missing = {path.name for path in native.trellis_vulkan_multiview_missing_files()}
            self.assertTrue({"tex_dec.gguf", "tex_flow_512.gguf", "tex_flow_1024.gguf"} <= missing)

    def test_vulkan_multiview_download_uses_its_own_model_id(self):
        readiness = {"trellis_cpp_ready": True, "trellis_vulkan_multiview_ready": False, "trellis_refiner_ready": False}
        with TemporaryDirectory() as directory:
            with patch("backend.app.main.DOWNLOADS_DIR", Path(directory)), \
                 patch("backend.app.main._model_readiness", return_value=readiness), \
                 patch("backend.app.main._gpu_info", return_value={"cuda": False, "vulkan": True}):
                tasks = BackgroundTasks()
                state = asyncio.run(download_model("trellis-cpp-multiview", tasks))
        try:
            self.assertEqual(state.status, "queued")
            self.assertEqual(state.model, "trellis-cpp-multiview")
            self.assertEqual(tasks.tasks[0].func.__name__, "_execute_download")
        finally:
            downloads.pop(state.id, None)

    def test_vulkan_runtime_install_and_existing_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "release.zip"
            with zipfile.ZipFile(source, "w") as archive:
                for name in bootstrap.VULKAN_FILES:
                    archive.writestr(name, b"runtime")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            destination = root / "managed"
            with patch.object(native, "trellis_cli", return_value=None), \
                 patch.object(native, "trellis_vulkan_install_dir", return_value=destination), \
                 patch.object(vulkan, "discover_gpu", return_value=("AMD Radeon RX 7700 XT", None)), \
                 patch.object(bootstrap, "VULKAN_SHA256", digest), \
                 patch.object(bootstrap, "download_release", side_effect=lambda url, target: shutil.copyfile(source, target)) as download, \
                 patch.dict("os.environ", {"TRELLIS_CPP_EXE": "", "TRELLIS_CPP_DIR": ""}):
                bootstrap.install_vulkan_runtime()
                self.assertEqual({item.name for item in destination.iterdir()}, bootstrap.VULKAN_FILES)
                self.assertEqual((destination / "trellis-server.exe").read_bytes(), b"runtime")
                download.assert_called_once()

            with patch.object(native, "trellis_cli", return_value=destination / "trellis-server.exe"), \
                 patch.object(bootstrap, "download_release") as download:
                bootstrap.install_vulkan_runtime()
                download.assert_not_called()

    def test_vulkan_runtime_rejects_bad_checksum(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "managed"
            with patch.object(native, "trellis_cli", return_value=None), \
                 patch.object(native, "trellis_vulkan_install_dir", return_value=destination), \
                 patch.object(vulkan, "discover_gpu", return_value=("AMD Radeon", None)), \
                 patch.object(bootstrap, "download_release", side_effect=lambda url, target: target.write_bytes(b"bad archive")), \
                 patch.dict("os.environ", {"TRELLIS_CPP_EXE": "", "TRELLIS_CPP_DIR": ""}):
                with self.assertRaisesRegex(RuntimeError, "checksum"):
                    bootstrap.install_vulkan_runtime()
            self.assertFalse(destination.exists())

    def test_vulkan_multiview_runtime_install_is_separate_and_checksum_verified(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "release.zip"
            with zipfile.ZipFile(source, "w") as archive:
                for name in bootstrap.VULKAN_MULTIVIEW_FILES:
                    archive.writestr(name, b"runtime")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            destination = root / "multiview"
            with patch.object(native, "trellis_vulkan_multiview_dir", return_value=destination), \
                 patch.object(vulkan, "discover_gpu", return_value=("AMD Radeon RX 7700 XT", None)), \
                 patch.object(bootstrap, "VULKAN_MULTIVIEW_SHA256", digest), \
                 patch.object(bootstrap, "download_release", side_effect=lambda url, target: shutil.copyfile(source, target)) as download:
                bootstrap.install_vulkan_multiview_runtime()
                bootstrap.install_vulkan_multiview_runtime()
            self.assertEqual({item.name for item in destination.iterdir()}, bootstrap.VULKAN_MULTIVIEW_FILES)
            download.assert_called_once()

            bad_destination = root / "bad-multiview"
            with patch.object(native, "trellis_vulkan_multiview_dir", return_value=bad_destination), \
                 patch.object(vulkan, "discover_gpu", return_value=("AMD Radeon RX 7700 XT", None)), \
                 patch.object(bootstrap, "download_release", side_effect=lambda url, target: target.write_bytes(b"bad archive")):
                with self.assertRaisesRegex(RuntimeError, "checksum"):
                    bootstrap.install_vulkan_multiview_runtime()
            self.assertFalse(bad_destination.exists())

    def test_gpu_capabilities_fall_back_to_vulkan(self):
        import torch
        from backend.app.main import _gpu_info

        with patch("backend.app.main.subprocess.run", side_effect=FileNotFoundError), \
             patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(vulkan, "discover_gpu", return_value=("AMD Radeon RX 7700 XT", None)):
            gpu = _gpu_info()
        self.assertTrue(gpu["available"])
        self.assertTrue(gpu["vulkan"])
        self.assertEqual(gpu["name"], "AMD Radeon RX 7700 XT")
        self.assertFalse(gpu["cuda"])
        self.assertFalse(gpu["native_inference_ready"])

    def test_vulkan_discovery_returns_raw_index_of_preferred_discrete_gpu(self):
        loader = MagicMock()

        def enumerate_devices(instance, count, devices):
            count._obj.value = 3
            if devices is not None:
                devices[0], devices[1], devices[2] = 1, 2, 3
            return 0

        def get_properties(device, buffer):
            properties = ctypes.cast(buffer, ctypes.POINTER(vulkan._PhysicalDevicePropertiesPrefix)).contents
            properties.deviceType, properties.deviceName = {
                1: (4, b"CPU"),
                2: (1, b"Integrated"),
                3: (2, b"Discrete"),
            }[device]

        loader.vkCreateInstance.return_value = 0
        loader.vkEnumeratePhysicalDevices.side_effect = enumerate_devices
        loader.vkGetPhysicalDeviceProperties.side_effect = get_properties
        with patch.object(vulkan.ctypes, "WinDLL", return_value=loader):
            device, diagnostic = vulkan.discover_gpu_device()
        self.assertEqual(device, (2, "Discrete"))
        self.assertIsNone(diagnostic)

    def test_model_download_failure_keeps_actual_error(self):
        from backend.app.main import DownloadState, _run_model_download

        with TemporaryDirectory() as directory:
            process = subprocess.CompletedProcess(args=[], returncode=1)
            process.stdout = iter(["RuntimeError: No usable Vulkan GPU was detected.\n"])
            process.wait = lambda: process.returncode
            state = DownloadState(id="download", model="trellis-cpp")
            with patch("backend.app.main.DOWNLOADS_DIR", Path(directory)), \
                 patch("backend.app.main.subprocess.Popen", return_value=process):
                _run_model_download(state)
            self.assertEqual(state.status, "failed")
            self.assertIn("No usable Vulkan GPU", state.error)

    def test_trellis_input_letterboxing_preserves_aspect_with_transparent_padding(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "portrait.png"
            Image.new("RGB", (508, 800), (100, 80, 60)).save(source)
            with Image.open(io.BytesIO(native.prepare_trellis_input(source))) as prepared:
                self.assertEqual(prepared.size, (1024, 1024))
                alpha = prepared.getchannel("A")
                self.assertEqual(alpha.getbbox(), (187, 0, 837, 1024))
                self.assertEqual(alpha.getpixel((0, 0)), 0)
                self.assertEqual(alpha.getpixel((512, 512)), 255)

    def test_multiview_generation_requires_two_or_three_total_views(self):
        request = JobRequest(
            kind="generate",
            source_artifact_id="front",
            multi_view=True,
        )
        front = Artifact(id="front", name="front.png", kind="image", path="front.png", size_bytes=1, created_at=0)
        with patch("backend.app.main.read_artifact", return_value=front):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(create_job(request, BackgroundTasks()))
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("at least one additional view", error.exception.detail)

        too_many_views = JobRequest(
            kind="generate",
            source_artifact_id="front",
            multi_view=True,
            view_artifact_ids={"left": "left", "back": "back", "right": "right"},
        )
        with self.assertRaises(HTTPException) as error:
            asyncio.run(create_job(too_many_views, BackgroundTasks()))
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("up to three images", error.exception.detail)

    def test_multiview_generation_requires_fp8_models(self):
        request = JobRequest(
            kind="generate",
            source_artifact_id="front",
            multi_view=True,
            view_artifact_ids={"left": "left"},
        )
        artifacts = {
            "front": Artifact(id="front", name="front.png", kind="image", path="front.png", size_bytes=1, created_at=0),
            "left": Artifact(id="left", name="left.png", kind="image", path="left.png", size_bytes=1, created_at=0),
        }
        readiness = {"trellis_cpp_ready": True, "trellis_refiner_ready": False, "instant_meshes_ready": False}
        with patch("backend.app.main.read_artifact", side_effect=artifacts.__getitem__), patch("backend.app.main._model_readiness", return_value=readiness), patch("backend.app.main._gpu_info", return_value={"cuda": True, "vulkan": False}):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(create_job(request, BackgroundTasks()))
        self.assertEqual(error.exception.status_code, 409)
        self.assertIn("TRELLIS.2 FP8", error.exception.detail)

    def test_multiview_generation_queues_when_fp8_is_ready_without_cpp_models(self):
        request = JobRequest(
            kind="generate",
            source_artifact_id="front",
            multi_view=True,
            view_artifact_ids={"left": "left"},
        )
        artifacts = {
            "front": Artifact(id="front", name="front.png", kind="image", path="front.png", size_bytes=1, created_at=0),
            "left": Artifact(id="left", name="left.png", kind="image", path="left.png", size_bytes=1, created_at=0),
        }
        readiness = {"trellis_cpp_ready": False, "trellis_refiner_ready": True, "instant_meshes_ready": False}
        with TemporaryDirectory() as directory:
            with patch("backend.app.main.read_artifact", side_effect=artifacts.__getitem__), patch("backend.app.main._model_readiness", return_value=readiness), patch("backend.app.main._gpu_info", return_value={"cuda": True, "vulkan": False}), patch("backend.app.main.JOBS_DIR", Path(directory)):
                tasks = BackgroundTasks()
                job = asyncio.run(create_job(request, tasks))
        try:
            self.assertEqual(job.status, "queued")
            self.assertEqual(len(tasks.tasks), 1)
            self.assertEqual(tasks.tasks[0].func.__name__, "_execute_job")
            self.assertIs(tasks.tasks[0].args[1], request)
        finally:
            jobs.pop(job.id, None)

    def test_vulkan_multiview_requires_its_own_runtime_and_queues_without_fp8(self):
        request = JobRequest(kind="generate", source_artifact_id="front", multi_view=True, view_artifact_ids={"back": "back"})
        artifacts = {
            "front": Artifact(id="front", name="front.png", kind="image", path="front.png", size_bytes=1, created_at=0),
            "back": Artifact(id="back", name="back.png", kind="image", path="back.png", size_bytes=1, created_at=0),
        }
        readiness = {"trellis_cpp_ready": True, "trellis_vulkan_multiview_ready": False, "trellis_refiner_ready": False}
        with TemporaryDirectory() as directory:
            with patch("backend.app.main.read_artifact", side_effect=artifacts.__getitem__), \
                 patch("backend.app.main._model_readiness", return_value=readiness), \
                 patch("backend.app.main._gpu_info", return_value={"cuda": False, "vulkan": True}), \
                 patch("backend.app.main.JOBS_DIR", Path(directory)):
                with self.assertRaises(HTTPException) as error:
                    asyncio.run(create_job(request, BackgroundTasks()))
                self.assertEqual(error.exception.status_code, 409)
                self.assertIn("Vulkan multi-view", error.exception.detail)
                readiness["trellis_vulkan_multiview_ready"] = True
                tasks = BackgroundTasks()
                job = asyncio.run(create_job(request, tasks))
        try:
            self.assertEqual(job.status, "queued")
            self.assertEqual(len(tasks.tasks), 1)
        finally:
            jobs.pop(job.id, None)

    def test_vulkan_multiview_server_sends_each_named_image_in_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            views = {}
            for direction in ("front", "left", "back"):
                image = root / f"{direction}.png"
                Image.new("RGB", (4, 4), "red").save(image)
                views[direction] = image
            server = MagicMock()
            server.stdout = iter(())
            server.poll.return_value = None
            response = MagicMock(ok=True, content=b"model")
            output = root / "result.glb"
            with patch.object(native, "trellis_vulkan_multiview_ready", return_value=True), \
                 patch.object(native, "trellis_vulkan_multiview_dir", return_value=root), \
                 patch.object(vulkan, "discover_gpu_device", return_value=((5, "AMD Radeon"), None)), \
                 patch.dict("os.environ", {}, clear=True), \
                 patch("backend.app.native.subprocess.Popen", return_value=server) as popen, \
                 patch("requests.get", return_value=MagicMock(ok=True)), \
                 patch("requests.post", return_value=response) as post:
                result = native.run_trellis_vulkan_multiview(views, output, 512, seed=7)
            self.assertEqual(output.read_bytes(), b"model")
            self.assertTrue(result["textured"])
            self.assertEqual(result["backend"], "trellis.cpp-vulkan-multiview")
            self.assertNotIn("--no-texture", popen.call_args.args[0])
            self.assertEqual(popen.call_args.kwargs["env"]["GGML_VK_VISIBLE_DEVICES"], "5")
            self.assertEqual(post.call_args.kwargs["data"]["azimuths"], "front,left,back")
            self.assertEqual([entry[1][0] for entry in post.call_args.kwargs["files"]], ["front.png", "left.png", "back.png"])
            self.assertEqual(post.call_args.kwargs["data"]["seed"], "7")

    def test_vulkan_multiview_honors_explicit_device_selection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "front.png"
            Image.new("RGB", (4, 4), "red").save(image)
            server = MagicMock()
            server.stdout = iter(())
            server.poll.return_value = None
            with patch.dict("os.environ", {"GGML_VK_VISIBLE_DEVICES": "1"}), \
                 patch.object(vulkan, "discover_gpu_device") as discover, \
                 patch("backend.app.native.subprocess.Popen", return_value=server) as popen, \
                 patch("requests.get", return_value=MagicMock(ok=True)), \
                 patch("requests.post", return_value=MagicMock(ok=True, content=b"model")):
                native._run_trellis_server(root / "server.exe", {"front": image}, root / "result.glb", 512, 0, False, None, select_vulkan_gpu=True)
            discover.assert_not_called()
            self.assertIsNone(popen.call_args.kwargs["env"])

    def test_vulkan_multiview_job_uses_vulkan_generator(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = {
                direction: Artifact(id=direction, name=f"{direction}.png", kind="image", path=str(root / f"{direction}.png"), size_bytes=1, created_at=0)
                for direction in ("front", "left")
            }
            request = JobRequest(kind="generate", source_artifact_id="front", multi_view=True, view_artifact_ids={"left": "left"}, seed=42)
            job = JobState(id="vulkan-test", kind="generate")

            def generate(views, output, resolution, seed, progress):
                output.write_bytes(b"g" * 64)
                return {"backend": "trellis.cpp-vulkan-multiview", "textured": True}

            with patch("backend.app.main.ARTIFACTS", root), \
                 patch("backend.app.main.read_artifact", side_effect=artifacts.__getitem__), \
                 patch("backend.app.main._gpu_info", return_value={"cuda": False, "vulkan": True}), \
                 patch("backend.app.main._job_log"), \
                 patch("backend.app.main.save_artifact", return_value=artifacts["front"]) as save, \
                 patch.object(native, "run_trellis_vulkan_multiview", side_effect=generate) as vulkan_generate, \
                 patch.object(native, "run_trellis_multiview") as cuda_generate:
                asyncio.run(_execute_job(job, request))
            self.assertEqual(job.status, "completed")
            cuda_generate.assert_not_called()
            self.assertEqual(set(vulkan_generate.call_args.args[0]), {"front", "left"})
            self.assertEqual(vulkan_generate.call_args.args[3], 42)
            self.assertEqual(save.call_args.kwargs["metadata"]["backend"], "trellis.cpp-vulkan-multiview")

    def test_multiview_refine_requires_front_and_additional_views(self):
        source = Artifact(id="mesh", name="mesh.glb", kind="glb", path="mesh.glb", size_bytes=1, created_at=0)
        left = Artifact(id="left", name="left.png", kind="image", path="left.png", size_bytes=1, created_at=0)
        readiness = {"trellis_cpp_ready": False, "trellis_refiner_ready": True, "instant_meshes_ready": False}

        missing_front = JobRequest(
            kind="retopologize",
            source_artifact_id="mesh",
            refine_multi_view=True,
            refine_view_artifact_ids={"left": "left"},
        )
        with patch("backend.app.main.read_artifact", side_effect={"mesh": source, "left": left}.__getitem__):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(create_job(missing_front, BackgroundTasks()))
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("front reference", error.exception.detail)

        missing_additional = JobRequest(
            kind="retopologize",
            source_artifact_id="mesh",
            refine_multi_view=True,
            settings={"refine_image_artifact_id": "front"},
        )
        front = Artifact(id="front", name="front.png", kind="image", path="front.png", size_bytes=1, created_at=0)
        with patch("backend.app.main.read_artifact", side_effect={"mesh": source, "front": front}.__getitem__):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(create_job(missing_additional, BackgroundTasks()))
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("at least one additional view", error.exception.detail)

        request = JobRequest(
            kind="retopologize",
            source_artifact_id="mesh",
            refine_multi_view=True,
            refine_view_artifact_ids={"left": "left"},
            settings={"refine_image_artifact_id": "front"},
        )
        artifacts = {"mesh": source, "front": front, "left": left}
        with TemporaryDirectory() as directory:
            with patch("backend.app.main.read_artifact", side_effect=artifacts.__getitem__), patch("backend.app.main._model_readiness", return_value=readiness), patch("backend.app.main.JOBS_DIR", Path(directory)):
                tasks = BackgroundTasks()
                job = asyncio.run(create_job(request, tasks))
        try:
            self.assertEqual(job.status, "queued")
            self.assertEqual(tasks.tasks[0].func.__name__, "_execute_job")
            self.assertIs(tasks.tasks[0].args[1], request)
        finally:
            jobs.pop(job.id, None)

    def test_native_multiview_worker_spec_preserves_named_views_and_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            views = {}
            for direction in ("front", "left", "back"):
                image = root / f"{direction}.png"
                image.write_bytes(b"image")
                views[direction] = image
            output = root / "result.glb"
            with patch("backend.app.native.trellis_refiner_ready", return_value=True), patch("backend.app.native.run_process") as run_process:
                result = native.run_trellis_multiview(views, output, 1024, seed=123)

        command = run_process.call_args.args[0]
        spec = json.loads(command[2])
        self.assertEqual(spec["operation"], "generate-multiview")
        self.assertEqual(spec["seed"], 123)
        self.assertEqual(set(spec["view_images"]), {"front", "left", "back"})
        self.assertEqual(result["view_count"], 3)
        self.assertEqual(result["backend"], "trellis2-fp8-multiview")

    def test_native_refine_worker_spec_preserves_named_views(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            mesh = root / "model.glb"
            front = root / "front.png"
            left = root / "left.png"
            for path in (mesh, front, left):
                path.write_bytes(b"asset")
            output = root / "refined.glb"
            with patch("backend.app.native.trellis_refiner_ready", return_value=True), patch("backend.app.native.run_process") as run_process:
                result = native.run_trellis_ai_refine(mesh, front, output, 12000, view_images={"left": left})

        spec = json.loads(run_process.call_args.args[0][2])
        self.assertEqual(spec["operation"], "refine")
        self.assertEqual(set(spec["view_images"]), {"front", "left"})
        self.assertEqual(result["view_count"], 2)
        self.assertEqual(result["texture_transfer"], "trellis2-multiview-pbr")

    def test_fp8_worker_passes_named_views_and_seed_to_generator(self):
        calls = {}

        class FakeGlb:
            def export(self, path, file_type):
                Path(path).write_bytes(b"valid-glb" * 10)

        class FakeGenerator:
            def process(self, **kwargs):
                calls["generation"] = kwargs
                return "fused-mesh", None

        class FakeExporter:
            def process(self, mesh, *args):
                calls["export"] = (mesh, args)
                return (FakeGlb(),)

        class FakeNodes:
            def pil2tensor(self, image):
                return image.size

            def Trellis2MeshWithVoxelMultiViewGenerator(self):
                return FakeGenerator()

            def Trellis2OvoxelExportToGLB(self):
                return FakeExporter()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            views = {}
            for direction in ("front", "left", "back"):
                path = root / f"{direction}.png"
                Image.new("RGB", (8, 8), (120, 90, 60)).save(path)
                views[direction] = path
            output = root / "result.glb"
            trellis2_fp8_worker._generate_multiview(FakeNodes(), "pipeline", views, output, 1024, 123)
            output_was_written = output.is_file()

        generation = calls["generation"]
        self.assertEqual(generation["seed"], 123)
        self.assertEqual(generation["pipeline_type"], "1024_cascade")
        self.assertEqual(generation["front_image"], (8, 8))
        self.assertEqual(generation["left_image"], (8, 8))
        self.assertEqual(generation["back_image"], (8, 8))
        self.assertEqual(calls["export"][0], "fused-mesh")
        self.assertTrue(output_was_written)

    def test_fp8_worker_restores_missing_sparse_decoder_config(self):
        with TemporaryDirectory() as directory:
            models_dir = Path(directory)
            decoder_dir = models_dir / "microsoft" / "TRELLIS-image-large" / "ckpts"
            decoder_dir.mkdir(parents=True)
            (decoder_dir / "ss_dec_conv3d_16l8_fp16.safetensors").write_bytes(b"weights")
            config_path = decoder_dir / "ss_dec_conv3d_16l8_fp16.json"
            config = {"name": "SparseStructureDecoder", "args": {}}

            def download_config(repo_id, filename, local_dir):
                self.assertEqual(repo_id, "microsoft/TRELLIS-image-large")
                self.assertEqual(filename, "ckpts/ss_dec_conv3d_16l8_fp16.json")
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(config), encoding="utf-8")
                return str(target)

            with patch("huggingface_hub.hf_hub_download", side_effect=download_config) as download:
                trellis2_fp8_worker._ensure_sparse_structure_decoder_config(models_dir)

            download.assert_called_once_with(
                repo_id="microsoft/TRELLIS-image-large",
                filename="ckpts/ss_dec_conv3d_16l8_fp16.json",
                local_dir=str(models_dir / "microsoft" / "TRELLIS-image-large"),
            )
            self.assertEqual(json.loads(config_path.read_text(encoding="utf-8")), config)

    def test_fp8_refine_fuses_all_views_for_geometry_and_texture(self):
        calls = {}

        class FakeLoadMesh:
            def load(self, path):
                return ("source-mesh",)

        class FakeRefiner:
            def process(self, *args):
                calls["refiner"] = args
                return ("refined-mesh", None)

        class FakeReconstructor:
            def process(self, *args):
                return ("reconstructed-mesh",)

        class FakeSimplifier:
            def process(self, *args):
                return ("simplified-mesh",)

        class FakeMeshConverter:
            def process(self, *args):
                return ("final-mesh",)

        class FakeNodes:
            def Trellis2LoadMesh(self):
                return FakeLoadMesh()

            def Trellis2MeshRefiner(self):
                return FakeRefiner()

            def Trellis2ReconstructMeshWithQuad(self):
                return FakeReconstructor()

            def Trellis2SimplifyMesh(self):
                return FakeSimplifier()

            def Trellis2MeshWithVoxelToTrimesh(self):
                return FakeMeshConverter()

        views = {"front": "front-image", "left": "left-image"}
        nodes = FakeNodes()
        with patch.object(trellis2_fp8_worker, "_texture_multiview", return_value="textured-mesh") as texture, patch.object(trellis2_fp8_worker, "_export") as export:
            trellis2_fp8_worker._refine(nodes, "pipeline", "image-batch", Path("input.glb"), Path("output.glb"), 1024, 12000, False, texture_views=views)

        self.assertEqual(calls["refiner"][2], "image-batch")
        self.assertEqual(calls["refiner"][21], 2)
        texture.assert_called_once_with(nodes, "pipeline", views, "final-mesh", 1024)
        export.assert_called_once_with("textured-mesh", Path("output.glb"))
