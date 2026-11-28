"""Local stdio MCP bridge to the running Spartrellis Studio API."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

API = "http://127.0.0.1:8000/api"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MODEL_EXTENSIONS = {".glb", ".gltf", ".fbx", ".obj"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

mcp = FastMCP(
    "Spartrellis Studio",
    instructions=(
        "Connects to the local Spartrellis Studio API, which must already be running. "
        "Upload local reference images and models first, then use their artifact IDs to "
        "start jobs. Generation and refinement consume GPU resources and may take a long "
        "time; ask the user before starting them. Check job status using the returned ID. "
        "Never treat a queued job as a completed model."
    ),
)


def _id(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ToolError("Artifact and job IDs must be 32 lowercase hexadecimal characters.")
    return value


async def _request(method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(base_url=API, timeout=30, trust_env=False) as client:
            response = await client.request(method, endpoint, **kwargs)
    except httpx.RequestError as exc:
        raise ToolError(
            "Cannot reach the local Spartrellis API at 127.0.0.1:8000. "
            "Start Spartrellis Studio and try again."
        ) from exc
    if response.is_error:
        try:
            body = response.json()
            detail = body.get("detail", body) if isinstance(body, dict) else body
        except ValueError:
            detail = response.text
        raise ToolError(f"Spartrellis API returned HTTP {response.status_code}: {detail}")
    try:
        result = response.json()
    except ValueError as exc:
        raise ToolError("Spartrellis API returned invalid JSON.") from exc
    if not isinstance(result, dict):
        raise ToolError("Spartrellis API returned an unexpected response.")
    return result


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
async def studio_status() -> dict[str, Any]:
    """Get local GPU, installed model, and studio readiness information."""
    return await _request("GET", "/system/capabilities")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
async def upload_asset(path: str) -> dict[str, Any]:
    """Upload an absolute local image or model path and return its artifact ID.

    Supported images: PNG, JPG, WebP. Models: GLB, GLTF, FBX, OBJ.
    The Studio API limits uploads to 100 MiB. Upload only files the user authorized.
    """
    file_path = Path(path).expanduser()
    if not file_path.is_absolute() or not file_path.is_file():
        raise ToolError("Provide an absolute path to an existing local file.")
    if file_path.suffix.lower() not in IMAGE_EXTENSIONS | MODEL_EXTENSIONS:
        raise ToolError("Unsupported file type. Use PNG, JPG, WebP, GLB, GLTF, FBX, or OBJ.")
    if file_path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ToolError("File exceeds the Studio API's 100 MiB upload limit.")
    try:
        with file_path.open("rb") as file:
            return await _request("POST", "/assets/upload", files={"file": (file_path.name, file)})
    except OSError as exc:
        raise ToolError(f"Could not read the specified file: {exc}") from exc


def _views(left_image_id: str | None, back_image_id: str | None) -> dict[str, str]:
    return {
        direction: _id(value)
        for direction, value in (("left", left_image_id), ("back", back_image_id))
        if value is not None
    }


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
async def generate_model(
    front_image_id: str,
    left_image_id: str | None = None,
    back_image_id: str | None = None,
    resolution: Literal[512, 768, 1024] = 768,
    seed: Annotated[int, Field(ge=0, le=2_147_483_647)] = 0,
) -> dict[str, Any]:
    """Start an image-to-3D job using uploaded image artifact IDs.

    Optionally provide left and/or back views for multi-view generation. Returns
    a job ID immediately; use get_job to check for completion.
    """
    views = _views(left_image_id, back_image_id)
    return await _request("POST", "/jobs", json={
        "kind": "generate",
        "source_artifact_id": _id(front_image_id),
        "multi_view": bool(views),
        "view_artifact_ids": views,
        "resolution": resolution,
        "seed": seed,
    })


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
async def refine_model(
    model_id: str,
    front_image_id: str | None = None,
    left_image_id: str | None = None,
    back_image_id: str | None = None,
    target_vertices: Annotated[int, Field(ge=500, le=1_000_000)] = 10000,
    repair_holes: bool = False,
) -> dict[str, Any]:
    """Start a Refine job from a model artifact ID and optional reference images.

    An imported model requires a front image; generated models can reuse their
    original reference. Multi-view Refine requires an explicit front image and
    at least one left or back image. Check completion with get_job.
    """
    views = _views(left_image_id, back_image_id)
    if views and not front_image_id:
        raise ToolError("Multi-view Refine requires an explicit front image artifact ID.")
    settings: dict[str, Any] = {"repair_holes": repair_holes}
    if front_image_id is not None:
        settings["refine_image_artifact_id"] = _id(front_image_id)
    return await _request("POST", "/jobs", json={
        "kind": "retopologize",
        "source_artifact_id": _id(model_id),
        "refine_multi_view": bool(views),
        "refine_view_artifact_ids": views,
        "target_vertices": target_vertices,
        "settings": settings,
    })


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
async def get_job(job_id: str) -> dict[str, Any]:
    """Get a job's status, progress, errors, and output artifact ID.

    A completed job also includes a local download URL for its GLB.
    """
    job = await _request("GET", f"/jobs/{_id(job_id)}")
    if job.get("status") == "completed" and job.get("output_artifact_id"):
        job["download_url"] = f"{API}/assets/{_id(job['output_artifact_id'])}/download"
    return job


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
async def list_models() -> dict[str, Any]:
    """List refined models in the Studio library with their sizes and triangle counts."""
    return await _request("GET", "/models")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
async def model_details(model_id: str) -> dict[str, Any]:
    """Inspect an existing GLB or glTF artifact's geometry and file size."""
    return await _request("GET", f"/assets/{_id(model_id)}/details")


if __name__ == "__main__":
    mcp.run(transport="stdio")
