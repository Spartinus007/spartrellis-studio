import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError

from backend import mcp_server
from backend.app import main as studio


FRONT = "a" * 32
LEFT = "b" * 32
MODEL = "c" * 32
JOB = "d" * 32


class McpToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate_and_refine_submit_named_views(self):
        with patch.object(mcp_server, "_request", new_callable=AsyncMock, return_value={"id": JOB}) as request:
            await mcp_server.generate_model(FRONT, left_image_id=LEFT, seed=42)
            self.assertEqual(request.call_args.kwargs["json"], {
                "kind": "generate", "source_artifact_id": FRONT, "multi_view": True,
                "view_artifact_ids": {"left": LEFT}, "resolution": 768, "seed": 42,
            })
            await mcp_server.refine_model(MODEL, front_image_id=FRONT, back_image_id=LEFT)
            self.assertEqual(request.call_args.kwargs["json"], {
                "kind": "retopologize", "source_artifact_id": MODEL,
                "refine_multi_view": True, "refine_view_artifact_ids": {"back": LEFT},
                "target_vertices": 10000,
                "settings": {"repair_holes": False, "refine_image_artifact_id": FRONT},
            })
            with self.assertRaisesRegex(ToolError, "requires an explicit front"):
                await mcp_server.refine_model(MODEL, left_image_id=LEFT)
            with self.assertRaisesRegex(ToolError, "32 lowercase hexadecimal"):
                await mcp_server.get_job("../jobs")

    async def test_upload_and_api_error(self):
        requests = []

        def handler(request):
            requests.append(request)
            if request.url.path.endswith("/assets/upload"):
                self.assertIn(b"file contents", request.read())
                return httpx.Response(200, json={"id": FRONT})
            return httpx.Response(409, json={"detail": "Download the model first"})

        real_client = httpx.AsyncClient

        def client_factory(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        with TemporaryDirectory() as directory:
            image = Path(directory) / "front.png"
            image.write_bytes(b"file contents")
            with patch.object(mcp_server.httpx, "AsyncClient", side_effect=client_factory):
                result = await mcp_server.upload_asset(str(image))
                self.assertEqual(result["id"], FRONT)
                with self.assertRaisesRegex(ToolError, "HTTP 409: Download the model first"):
                    await mcp_server.generate_model(FRONT)
        self.assertEqual(requests[0].url.path, "/api/assets/upload")
        self.assertEqual(requests[1].url.path, "/api/jobs")

    async def test_completed_job_exposes_download_url(self):
        with patch.object(mcp_server, "_request", new_callable=AsyncMock, return_value={
            "status": "completed", "output_artifact_id": MODEL,
        }):
            job = await mcp_server.get_job(JOB)
        self.assertEqual(job["download_url"], f"{mcp_server.API}/assets/{MODEL}/download")

    async def test_generation_and_refine_reach_studio_api(self):
        artifacts = {
            artifact_id: studio.Artifact(
                id=artifact_id, name=name, kind=kind, path=name, size_bytes=1, created_at=0,
            )
            for artifact_id, name, kind in (
                (FRONT, "front.png", "image"),
                (LEFT, "left.png", "image"),
                (MODEL, "model.glb", "glb"),
            )
        }
        real_client = httpx.AsyncClient

        def client_factory(**kwargs):
            return real_client(transport=httpx.ASGITransport(app=studio.app), **kwargs)

        readiness = {"trellis_cpp_ready": True, "trellis_refiner_ready": True, "instant_meshes_ready": False}
        with TemporaryDirectory() as directory:
            with patch.object(mcp_server.httpx, "AsyncClient", side_effect=client_factory), \
                 patch.object(studio, "read_artifact", side_effect=artifacts.__getitem__), \
                 patch.object(studio, "_model_readiness", return_value=readiness), \
                 patch.object(studio, "_execute_job", new_callable=AsyncMock) as worker, \
                 patch.object(studio, "JOBS_DIR", Path(directory)):
                generation = await mcp_server.generate_model(FRONT, left_image_id=LEFT)
                refinement = await mcp_server.refine_model(MODEL, front_image_id=FRONT, left_image_id=LEFT)
                self.assertEqual(generation["status"], "queued")
                self.assertEqual(refinement["status"], "queued")
                self.assertEqual(worker.await_count, 2)
                self.assertTrue(worker.await_args_list[0].args[1].multi_view)
                self.assertTrue(worker.await_args_list[1].args[1].refine_multi_view)
                studio.jobs.pop(generation["id"], None)
                studio.jobs.pop(refinement["id"], None)

    async def test_stdio_protocol_lists_and_calls_tools(self):
        script = Path(mcp_server.__file__).resolve()
        params = StdioServerParameters(command=sys.executable, args=[str(script)])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                self.assertEqual(
                    {tool.name for tool in tools.tools},
                    {"studio_status", "upload_asset", "generate_model", "refine_model",
                     "get_job", "list_models", "model_details"},
                )
                result = await session.call_tool("get_job", {"job_id": "../bad"})
                self.assertTrue(result.isError)
                self.assertIn("32 lowercase hexadecimal", json.dumps(result.model_dump()))


if __name__ == "__main__":
    unittest.main()
