"""First-run native dependency/model preparation.

This is intentionally separate from the API process. It may download several
gigabytes, and a failed download must never leave a partially loaded GPU worker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from tqdm.auto import tqdm as BaseTqdm


ROOT = Path(__file__).resolve().parents[1]
TRELLIS_CPP_MODELS = "ilintar/trellis2-gguf"
VULKAN_RELEASE = "https://github.com/pwilkin/trellis.cpp/releases/download/v0.4.3/trellis-vulkan-windows-x64.zip"
VULKAN_SHA256 = "a9566a1eed92c3ced893bb6e65b8a6d6d1b3a68c11724b8b1a2d8d6b5a0f8525"
VULKAN_MULTIVIEW_RELEASE = "https://github.com/Spartinus007/spartrellis-studio/releases/download/vulkan-multiview-20261128/trellis-vulkan-multiview-windows-x64.zip"
VULKAN_MULTIVIEW_SHA256 = "fe9786b188e020c2b4b7de3752f9b527d359cb1008938884f06ae9e116958fe0"
VULKAN_FILES = {"trellis-server.exe", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll"}
VULKAN_MULTIVIEW_FILES = VULKAN_FILES | {
    "LICENSE-trellis-cpp.txt", "LICENSE-ggml.txt", "LICENSE-cgltf.txt",
    "LICENSE-fqms.txt", "LICENSE-meshoptimizer.txt", "LICENSE-xatlas.h", "LICENSE-xatlas.cpp",
    "LICENSE-stb-image.h", "LICENSE-stb-image-write.h", "LICENSE-stb-image-resize.h",
    "LICENSE-cpp-httplib.h", "LICENSE-cpp-httplib.txt", "LICENSE-webp.txt",
    "LICENSE-webp-patents.txt",
}


class AISmithDownloadProgress(BaseTqdm):
    """Forward Hugging Face byte progress to the API as newline-delimited JSON."""

    file_name = ""
    file_index = 0
    file_count = 7

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)
        self._last_reported = -1

    def _report(self, force: bool = False) -> None:
        downloaded = int(self.n or 0)
        total = int(self.total or 0)
        if not force and total and downloaded - self._last_reported < max(1024 * 1024, total // 200):
            return
        self._last_reported = downloaded
        print(json.dumps({"event": "file_progress", "file": self.file_name, "index": self.file_index, "count": self.file_count, "bytes": downloaded, "total": total}), flush=True)

    def update(self, n=1):
        result = super().update(n)
        self._report()
        return result

    def close(self):
        self._report(force=True)
        return super().close()


def download_release(url: str, destination: Path) -> None:
    """Use Windows curl for GitHub release redirects, retrying/resuming partial data."""
    partial = destination.with_suffix(destination.suffix + ".part")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("Windows curl.exe was not found; install the trellis.cpp Vulkan release manually.")
    command = [curl, "--fail", "--location", "--retry", "5", "--retry-all-errors", "--retry-delay", "3", "--continue-at", "-", "--output", str(partial), url]
    result = subprocess.run(command, text=True, capture_output=True, timeout=1800)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-600:]
        raise RuntimeError(f"Could not download trellis.cpp Vulkan runtime with curl: {detail}")
    if not partial.exists() or partial.stat().st_size < 1024 * 1024:
        raise RuntimeError("trellis.cpp Vulkan runtime download was incomplete")
    partial.replace(destination)


def trellis_gguf_manifest() -> list[tuple[str, str, str]]:
    """Geometry-only bundle for the standalone trellis.cpp generator.

    The app invokes trellis.cpp with ``--no-texture``.  Final PBR texturing is
    performed by the FP8 refinement worker, so downloading the three C++
    texture GGUFs would only consume disk space.
    """
    filenames = (
        "birefnet.gguf", "dinov3.gguf", "shape_dec.gguf", "shape_flow_512.gguf",
        "shape_flow_1024.gguf", "ss_dec.gguf", "ss_flow.gguf",
    )
    return [(TRELLIS_CPP_MODELS, filename, filename) for filename in filenames]


def download_model_files(model_root: Path, manifest: list[tuple[str, str, str]] | None = None) -> None:
    """Fetch the standalone geometry bundle file-by-file."""
    from huggingface_hub import hf_hub_download

    if manifest is None:
        manifest = trellis_gguf_manifest()
    for index, (repo, remote, relative) in enumerate(manifest, start=1):
        path = model_root / relative
        if path.is_file() and path.stat().st_size > 0:
            print(f"[AISmith 3D] ({index}/{len(manifest)}) {relative} already present")
            continue
        for attempt in range(1, 4):
            try:
                AISmithDownloadProgress.file_name = relative
                AISmithDownloadProgress.file_index = index
                AISmithDownloadProgress.file_count = len(manifest)
                print(f"[AISmith 3D] ({index}/{len(manifest)}) Downloading {relative} (attempt {attempt}/3)...")
                hf_hub_download(repo_id=repo, filename=remote, local_dir=model_root, tqdm_class=AISmithDownloadProgress)
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Could not download {relative} after 3 attempts: {exc}") from exc
                print(f"[AISmith 3D] ({index}/{len(manifest)}) {relative} connection failed; retrying...")
                time.sleep(attempt * 2)


def _install_verified_runtime(destination: Path, url: str, checksum: str, files: set[str]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trellis-vulkan-", dir=destination.parent) as temp:
        temporary = Path(temp)
        archive = temporary / "vulkan.zip"
        download_release(url, archive)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != checksum:
            raise RuntimeError("trellis.cpp Vulkan runtime checksum does not match the pinned release.")
        extracted = temporary / "runtime"
        extracted.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            if set(bundle.namelist()) != files or len(bundle.namelist()) != len(files):
                raise RuntimeError("The trellis.cpp Vulkan archive has unexpected files.")
            for name in sorted(files):
                with bundle.open(name) as source, (extracted / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
        extracted.rename(destination)


def install_vulkan_runtime() -> None:
    from backend.app import native, vulkan

    if native.trellis_cli() is not None:
        return
    if os.name != "nt":
        raise RuntimeError("Automatic trellis.cpp Vulkan installation currently supports Windows only.")
    if os.getenv("TRELLIS_CPP_EXE", "").strip() or os.getenv("TRELLIS_CPP_DIR", "").strip():
        raise RuntimeError("The configured trellis.cpp runtime was not found. Fix TRELLIS_CPP_EXE or TRELLIS_CPP_DIR before downloading.")
    gpu_name, diagnostic = vulkan.discover_gpu()
    if not gpu_name:
        raise RuntimeError(f"No usable Vulkan GPU was detected. {diagnostic or 'Check your GPU driver.'}")
    destination = native.trellis_vulkan_install_dir()
    if destination.exists():
        raise RuntimeError(f"The managed Vulkan runtime directory is incomplete: {destination}. Remove or repair it before retrying.")
    print("[AISmith 3D] Downloading the trellis.cpp Vulkan runtime...", flush=True)
    _install_verified_runtime(destination, VULKAN_RELEASE, VULKAN_SHA256, VULKAN_FILES)
    print("[AISmith 3D] trellis.cpp Vulkan runtime installed.", flush=True)


def install_vulkan_multiview_runtime() -> None:
    from backend.app import native, vulkan

    destination = native.trellis_vulkan_multiview_dir()
    if all((destination / name).is_file() for name in VULKAN_MULTIVIEW_FILES):
        return
    if os.name != "nt":
        raise RuntimeError("Automatic Vulkan multi-view installation currently supports Windows only.")
    if destination.exists():
        raise RuntimeError(f"The Vulkan multi-view runtime directory is incomplete: {destination}. Remove or repair it before retrying.")
    gpu_name, diagnostic = vulkan.discover_gpu()
    if not gpu_name:
        raise RuntimeError(f"No usable Vulkan GPU was detected. {diagnostic or 'Check your GPU driver.'}")
    print("[AISmith 3D] Downloading the experimental Vulkan multi-view runtime...", flush=True)
    _install_verified_runtime(destination, VULKAN_MULTIVIEW_RELEASE, VULKAN_MULTIVIEW_SHA256, VULKAN_MULTIVIEW_FILES)
    print("[AISmith 3D] Vulkan multi-view runtime installed.", flush=True)


def download_trellis() -> None:
    from backend.app import native

    install_vulkan_runtime()
    model_root = native.trellis_model_dir()
    model_root.mkdir(parents=True, exist_ok=True)
    print("[AISmith 3D] Downloading the trellis.cpp geometry workflow one file at a time...")
    download_model_files(model_root)
    missing = [model_root / relative for _, _, relative in trellis_gguf_manifest() if not (model_root / relative).is_file()]
    if missing:
        formatted = "\n  - ".join(path.name for path in missing)
        raise RuntimeError(f"Trellis2 model download is incomplete. Missing:\n  - {formatted}")
    print("[AISmith 3D] trellis.cpp geometry workflow is ready.")


def download_trellis_multiview() -> None:
    from backend.app import native

    install_vulkan_multiview_runtime()
    model_root = native.trellis_model_dir()
    model_root.mkdir(parents=True, exist_ok=True)
    manifest = trellis_gguf_manifest() + [
        (TRELLIS_CPP_MODELS, name, name)
        for name in ("tex_dec.gguf", "tex_flow_512.gguf", "tex_flow_1024.gguf")
    ]
    print("[AISmith 3D] Downloading Vulkan multi-view geometry and texture models...", flush=True)
    download_model_files(model_root, manifest)
    missing = native.trellis_vulkan_multiview_missing_files()
    if missing:
        raise RuntimeError("Vulkan multi-view model download is incomplete: " + ", ".join(path.name for path in missing))
    print("[AISmith 3D] Vulkan multi-view workflow is ready.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--download-model", choices=("trellis-cpp", "trellis-cpp-multiview", "trellis2", "all"))
    args = parser.parse_args()
    if args.download_models:
        download_trellis()
    elif args.download_model:
        if args.download_model == "trellis-cpp-multiview":
            download_trellis_multiview()
        elif args.download_model in {"trellis-cpp", "trellis2", "all"}:
            download_trellis()


if __name__ == "__main__":
    main()
