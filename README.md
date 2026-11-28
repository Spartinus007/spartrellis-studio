# Spartrellis Studio — Local AI 3D

Spartrellis Studio is a Windows-local workspace for taking a reference image through 3D generation, AI-assisted refinement, texture painting, and browser-based rigging/animation. It keeps assets and inference on the local machine; large model files are deliberately downloaded from the app only when a user selects a workflow.

> Hackathon note: this repository contains the application and its source dependencies, but **does not include any model weights**. Use the in-app download controls after startup.

## What it does

| Workflow | Result | Prerequisites |
| --- | --- | --- |
| **Generate** | Image → geometry GLB through the native `trellis.cpp` CUDA or Vulkan worker | Compatible NVIDIA CUDA or Vulkan GPU, including AMD |
| **Multi-view Generate** | Fuse 2–3 named front, left, and back references into a textured GLB | NVIDIA CUDA GPU with TRELLIS.2 FP8, or experimental Windows Vulkan runtime and GGUF models |
| **Refine** | Use one or 2–3 named views to refine mesh geometry and generate PBR textures with TRELLIS.2 FP8 | NVIDIA CUDA-capable GPU |
| **Models** | Browse rotating previews of refined GLBs with file-size and polygon counts; reopen or download them | Modern browser |
| **Rig + Animate** | Fit a skeleton, bind weights, preview/select animation, export GLB | Modern browser; no GPU or Blender required |
| **Texture Paint** | Paint a mesh in the browser, bake a base-color texture, export GLB | Blender 4.2+ |
| **Appearance** | Toggle between light and night themes; the preference is saved locally | — |

The app runs its API locally at `127.0.0.1:8000` and its Vite UI locally at `127.0.0.1:5173`. It does not expose a ComfyUI server: the TRELLIS.2 refiner is invoked in an isolated local worker.

## Requirements

- Windows 10 or 11
- Python 3.11 or 3.12
- Node.js 20+ with npm
- For **single-image Generate**: a compatible GPU and current driver. A trellis.cpp CUDA installation is used if present; otherwise the Windows Vulkan runtime is downloaded automatically. AMD Vulkan support is not yet tested on an RX 7700 XT.
- For **Multi-view Generate**: NVIDIA CUDA with the FP8 models, or a Vulkan-compatible GPU with the experimental Vulkan multi-view runtime. The Vulkan path has not been tested on an RX 7700 XT.
- For **Refine**: NVIDIA GPU, current NVIDIA driver, and CUDA-compatible PyTorch. Vulkan does not enable Refine.
- For **Texture Paint** and Blender-assisted conversion: Blender 4.2 or later.

Disk space is required only when a model workflow is chosen in the UI: Generate downloads approximately 9.6 GB of geometry GGUFs; Vulkan multi-view adds approximately 5.7 GiB of texture GGUFs; Refine downloads approximately 8.8 GB for its FP8 runtime and models. Keep additional working space for generated assets.

Multi-view Generate and Refine require a front image and at least one additional, correctly labeled left-side or back image; the third view is optional. On Vulkan, Generate uses a separate C++ runtime and downloads three additional texture GGUFs; NVIDIA continues to use TRELLIS.2 FP8. More views increase processing time and do not guarantee improved results. Refine uses the views for both mesh geometry conditioning and multi-view PBR texturing. Single-image Refine remains available and generated assets continue to reuse their original reference image.

## Install and run

Clone the repository, then run the one-command launcher from PowerShell:

```powershell
git clone https://github.com/Spartinus007/spartrellis-studio.git
cd spartrellis-studio
.\start.ps1 -Install
```

This creates an isolated `.venv`, installs the Python and frontend dependencies, detects NVIDIA hardware, and starts the API and UI. Open [http://127.0.0.1:5173](http://127.0.0.1:5173).

To let the setup script install Blender through `winget` when it is missing:

```powershell
.\start.ps1 -Install -InstallBlender
```

The initial setup must be run in a PowerShell session permitted to create the virtual environment and install packages. Later launches need only:

```powershell
.\start.ps1
```

If an earlier studio API is still listening on port 8000, replace it with:

```powershell
.\start.ps1 -RestartApi
```

### Model downloads

After the UI opens, use its **Download models** action in the Generate or Refine workflow. The project intentionally does not download model weights during installation. Downloads are stored below `studio-data/`, which is ignored by Git.

For single-image Generate, the first download also installs the official Windows trellis.cpp Vulkan runtime when no existing trellis.cpp executable is found. The runtime archive is checksum-verified and kept separately under `studio-data/tools/trellis-cpp-vulkan`; existing installations are not overwritten. Vulkan GPU names can be detected without the Vulkan SDK, but VRAM usage is not reported for Vulkan devices. A detected GPU does not guarantee that its driver or available memory supports the model; try Fast mode first.

For Vulkan multi-view Generate, the in-app download installs a separate, checksum-verified experimental build of the upstream multi-view engine under `studio-data/tools/trellis-cpp-vulkan-multiview`. It reuses any existing geometry GGUFs and downloads the texture GGUFs when missing. Studio prefers a discrete Vulkan GPU; an existing `GGML_VK_VISIBLE_DEVICES` environment setting is respected. Start with Fast mode; memory requirements and compatibility depend on the GPU and driver.

Successful Refine jobs are automatically copied to the repository's `models/` folder and appear in the **Models** gallery. The gallery reads the associated mesh statistics from the local artifact library; generated model files are ignored by Git.

### Claude Desktop and Codex Desktop (MCP)

The local MCP server lets either assistant check Studio readiness, upload local reference images or models, start Generate or Refine jobs, check a job, and inspect refined models. It connects only to the running Studio API at `127.0.0.1:8000`; start Studio first with `.\start.ps1`. The MCP server does not start the API or download model weights.

On an existing installation, install the MCP dependencies once:

```powershell
.\.venv\Scripts\python.exe -m pip install "mcp>=1.12,<2" "httpx>=0.27,<1"
```

In the following examples, replace `D:\\Trellis 2` with the absolute path to your checkout if different. Keep any existing servers and settings when editing client configuration.

**Claude Desktop:** open Settings → Developer → Edit Config and add this entry under `mcpServers` in `%APPDATA%\Claude\claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "spartrellis": {
      "command": "D:\\Trellis 2\\.venv\\Scripts\\python.exe",
      "args": ["D:\\Trellis 2\\backend\\mcp_server.py"]
    }
  }
}
```

Quit and restart Claude Desktop to load the server.

**Codex Desktop:** add this table to `%USERPROFILE%\.codex\config.toml` (or use the desktop app's MCP server settings with the same command and argument):

```toml
[mcp_servers.spartrellis]
command = 'D:\Trellis 2\.venv\Scripts\python.exe'
args = ['D:\Trellis 2\backend\mcp_server.py']
```

Restart or refresh the client and confirm `spartrellis` appears in its MCP servers. The server uses local stdio; no remote MCP endpoint is exposed. It runs with your Windows account's permissions and can upload any supported local file whose absolute path is supplied, so approve tool calls only for files you intend to share with the assistant. Uploaded files are copied into Studio's local artifact storage (up to 100 MiB).

Example: ask the assistant to upload a front image and an optional left or back image, generate a model, and check the returned job ID. Jobs run asynchronously; a completed job provides an output artifact ID and local download URL. Refine accepts a model ID and optional reference IDs; imported models need a front image, and multi-view Refine requires a front image plus a left or back view. Successful Refine outputs also appear in the Models gallery. The assistant can inspect a job by its ID; there is no job-listing or cancellation MCP tool.

### Optional configuration

Copy `.env.example` to `.env` only when you need non-default paths:

```powershell
Copy-Item .env.example .env
```

| Variable | Purpose |
| --- | --- |
| `BLENDER_EXE` | Explicit Blender executable path |
| `TRELLIS_CPP_DIR` | Local `trellis.cpp` runtime directory |
| `TRELLIS_CPP_MODEL_DIR` | Geometry-model storage location |
| `AUTOREMESHER_EXE` | Optional AutoRemesher executable path |
| `PYTORCH_INDEX_URL` | Override the CUDA PyTorch package index |

## Verification

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m compileall -q backend
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
npm.cmd --prefix frontend run build
```

## Architecture

`reference image → native trellis.cpp geometry → TRELLIS.2 FP8 refine / reconstruct / PBR → Mesh2Motion rig + animation`

Heavyweight inference is serialized through a coordinator lease. TRELLIS.2 runs in a short-lived process, Blender stages are headless and short-lived, and tabs pass artifact IDs/files rather than large meshes through browser memory.

## License and acknowledgements

AISmith 3D’s original application code is available under the [MIT License](LICENSE). It incorporates or integrates third-party projects under their own licenses; their license texts remain with the relevant vendored source. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution, source links, and licensing details.

In particular, thank you to the maintainers and contributors of [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [trellis.cpp](https://github.com/ilintar/trellis.cpp), [trellis2cpp](https://github.com/rms80/trellis2cpp), [ComfyUI](https://github.com/comfyanonymous/ComfyUI), [ComfyUI-Trellis2](https://github.com/visualbruno/ComfyUI-Trellis2), [AutoRemesher](https://github.com/huxingyi/autoremesher), and [Mesh2Motion](https://github.com/Mesh2Motion/mesh2motion-app).

Model weights are downloaded separately and may have terms different from this repository. Review the applicable Hugging Face model cards and upstream project licenses before redistributing models or outputs.
