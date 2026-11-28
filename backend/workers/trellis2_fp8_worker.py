"""Isolated FP8 TRELLIS.2 generation and mesh-refinement worker.

This intentionally invokes the ComfyUI wrapper's Python nodes without starting
ComfyUI's server.  The model stack is loaded in this one-shot process so CUDA
memory is returned to Windows as soon as the job exits.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path


def _load_wrapper(wrapper_root: Path):
    init = wrapper_root / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "aismith_trellis2", init, submodule_search_locations=[str(wrapper_root)]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the managed TRELLIS.2 package")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return sys.modules["aismith_trellis2.nodes"]


def _load_nodes(runtime: Path):
    comfy = runtime / "ComfyUI"
    wrapper = comfy / "custom_nodes" / "ComfyUI-Trellis2"
    if not (comfy / "folder_paths.py").is_file() or not (wrapper / "nodes.py").is_file():
        raise RuntimeError("TRELLIS.2 FP8 is not installed. Download the model from Generate first.")
    sys.path.insert(0, str(comfy))
    import folder_paths

    # ComfyUI removed ``set_base_directory``.  This worker loads only the
    # wrapper nodes, so pointing its model registry at our managed runtime is
    # sufficient and works with both current and older ComfyUI builds.
    models_dir = str(runtime / "models")
    folder_paths.models_dir = models_dir
    for name, (paths, extensions) in folder_paths.folder_names_and_paths.items():
        folder_paths.folder_names_and_paths[name] = (
            [path.replace(str(comfy / "models"), models_dir) for path in paths], extensions
        )
    folder_paths.set_output_directory(str(runtime / "output"))
    folder_paths.set_temp_directory(str(runtime / "temp"))
    folder_paths.set_input_directory(str(runtime / "input"))
    return _load_wrapper(wrapper)


def _ensure_sparse_structure_decoder_config(models_dir: Path) -> None:
    decoder_name = "ss_dec_conv3d_16l8_fp16"
    decoder_dir = models_dir / "microsoft" / "TRELLIS-image-large" / "ckpts"
    config_path = decoder_dir / f"{decoder_name}.json"
    weights_path = decoder_dir / f"{decoder_name}.safetensors"
    if config_path.is_file() or not weights_path.is_file():
        return

    print("Restoring missing sparse-structure decoder config from Hugging Face", flush=True)
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        repo_id="microsoft/TRELLIS-image-large",
        filename=f"ckpts/{decoder_name}.json",
        local_dir=str(decoder_dir.parent),
    )
    if not config_path.is_file():
        raise RuntimeError(f"Hugging Face download did not create {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Downloaded sparse-structure decoder config is invalid: {config_path}") from exc


def _load_pipeline(nodes, gpu_first: bool = False):
    print("Loading TRELLIS.2-4B FP8", flush=True)
    # Current ComfyUI-Trellis2 unconditionally copies a helper config into
    # this directory before it checks the FP8 option.  The config itself is
    # tiny, but its parent needs to exist on a clean install.
    import folder_paths
    _ensure_sparse_structure_decoder_config(Path(folder_paths.models_dir))
    Path(folder_paths.models_dir, "microsoft", "TRELLIS.2-4B").mkdir(parents=True, exist_ok=True)
    return nodes.Trellis2LoadModel().process(
        modelname="visualbruno/TRELLIS.2-4B-FP8", backend="sdpa", device="cuda",
        low_vram=not gpu_first, keep_models_loaded=gpu_first, conv_backend="flex_gemm",
        sparse_backend="flash_attn", use_reconviagen=False,
    )[0]


def _image_tensor(nodes, path: Path):
    from PIL import Image

    with Image.open(path) as image:
        return nodes.pil2tensor(image.convert("RGBA"))


def _multiview_image_tensors(nodes, paths: dict[str, Path]):
    import torch
    from PIL import Image, ImageOps

    views = {}
    geometry_images = []
    for direction, path in paths.items():
        views[direction] = _image_tensor(nodes, path)
        with Image.open(path) as source:
            image = ImageOps.contain(source.convert("RGBA"), (1024, 1024), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
        canvas.alpha_composite(image, ((1024 - image.width) // 2, (1024 - image.height) // 2))
        geometry_images.append(nodes.pil2tensor(canvas))
    return views, torch.cat(geometry_images, dim=0)


def _export(trimesh, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    trimesh.export(output, file_type="glb")
    if not output.is_file() or output.stat().st_size < 64:
        raise RuntimeError("TRELLIS.2 did not produce a valid GLB")


def _texture(nodes, pipeline, image, trimesh, resolution: int):
    print("Generating PBR textures for final geometry", flush=True)
    return nodes.Trellis2MeshTexturing().process(
        pipeline, image, trimesh, random.randint(0, 0x7FFFFFFF),
        12, 3.0, 0.20, 3.0, resolution, 2048, "OPAQUE", False,
        0.0, 0.90, 1, False, False, 60.0, "euler", "telea", False,
        0.0, 4, 1.0,
    )[0]


def _texture_multiview(nodes, pipeline, views, trimesh, resolution: int):
    print(f"Generating PBR textures from {len(views)} named views", flush=True)
    texture_args = {
        "pipeline": pipeline,
        "front_image": views["front"],
        "trimesh": trimesh,
        "seed": random.randint(0, 0x7FFFFFFF),
        "texture_steps": 12,
        "texture_guidance_strength": 3.0,
        "texture_guidance_rescale": 0.20,
        "texture_rescale_t": 3.0,
        "resolution": resolution,
        "texture_size": 2048,
        "texture_alpha_mode": "OPAQUE",
        "double_side_material": False,
        "texture_guidance_interval_start": 0.0,
        "texture_guidance_interval_end": 0.90,
        "bake_on_vertices": False,
        "use_custom_normals": False,
        "mesh_cluster_threshold_cone_half_angle_rad": 60.0,
        "front_axis": "z",
        "blend_temperature": 1.0,
        "sampler": "euler",
        "inpainting": "telea",
        "verbose": False,
        "dino_lock": 0.0,
        "dino_substeps": 4,
        "dino_foundation_cap": 1.0,
    }
    for direction in ("back", "left", "right"):
        if direction in views:
            texture_args[f"{direction}_image"] = views[direction]
    return nodes.Trellis2MeshTexturingMultiView().process(**texture_args)[0]


def _generate(nodes, pipeline, image, output: Path, resolution: int) -> None:
    preset = "512" if resolution <= 512 else "1024_cascade"
    print(f"Generating {preset} geometry and PBR material", flush=True)
    mesh, _ = nodes.Trellis2MeshWithVoxelGenerator().process(
        pipeline, image, random.randint(0, 0x7FFFFFFF), preset,
        12, 12, 12, 49152, 1, 32, True, True, "euler", True, 1,
        "flood_fill", True,
    )
    print("Exporting textured GLB", flush=True)
    # This is the wrapper's native O-Voxel PBR export, preserving the generated
    # texture latent rather than baking a legacy source texture in Blender.
    glb = nodes.Trellis2OvoxelExportToGLB().process(
        mesh, 512 if resolution <= 512 else 1024, 2048, 250000
    )[0]
    _export(glb, output)


def _generate_multiview(nodes, pipeline, views: dict[str, Path], output: Path, resolution: int, seed: int) -> None:
    preset = "512" if resolution <= 512 else "1024_cascade"
    images = {direction: _image_tensor(nodes, path) for direction, path in views.items()}
    print(f"Fusing {len(images)} named views with the {preset} TRELLIS.2 pipeline", flush=True)
    generator_args = {
        "pipeline": pipeline,
        "front_image": images["front"],
        "seed": seed,
        "pipeline_type": preset,
        "sparse_structure_steps": 12,
        "sparse_structure_guidance_strength": 6.5,
        "sparse_structure_guidance_rescale": 0.05,
        "sparse_structure_rescale_t": 4.0,
        "shape_steps": 12,
        "shape_guidance_strength": 6.5,
        "shape_guidance_rescale": 0.05,
        "shape_rescale_t": 4.0,
        "texture_steps": 12,
        "texture_guidance_strength": 3.0,
        "texture_guidance_rescale": 0.2,
        "texture_rescale_t": 3.0,
        "max_num_tokens": 49152,
        "sparse_structure_resolution": 32,
        "generate_texture_slat": True,
        "sparse_structure_guidance_interval_start": 0.1,
        "sparse_structure_guidance_interval_end": 1.0,
        "shape_guidance_interval_start": 0.1,
        "shape_guidance_interval_end": 1.0,
        "texture_guidance_interval_start": 0.0,
        "texture_guidance_interval_end": 0.9,
        "use_tiled_decoder": True,
        "front_axis": "z",
        "blend_temperature": 1.0,
        "sampler": "euler",
        "fill_holes": True,
        "hole_iterations": 1,
        "verbose": False,
        "dino_lock": 0.0,
        "dino_substeps": 4,
        "hole_fill_algorithm": "flood_fill",
        "dino_foundation_cap": 1.0,
        "keep_only_shell": True,
    }
    for direction in ("back", "left", "right"):
        if direction in images:
            generator_args[f"{direction}_image"] = images[direction]
    mesh, _ = nodes.Trellis2MeshWithVoxelMultiViewGenerator().process(**generator_args)
    print("Exporting fused, textured GLB", flush=True)
    glb = nodes.Trellis2OvoxelExportToGLB().process(
        mesh, 512 if resolution <= 512 else 1024, 2048, 250000
    )[0]
    _export(glb, output)


def _refine(nodes, pipeline, image, input_mesh: Path, output: Path, resolution: int, target_faces: int, repair_holes: bool, safe_reconstruction: bool = False, texture_views=None) -> None:
    print("Loading source mesh", flush=True)
    source = nodes.Trellis2LoadMesh().load(str(input_mesh))[0]
    print(f"Refining geometry at {resolution}", flush=True)
    max_views = len(texture_views) if texture_views else 1
    refined, _ = nodes.Trellis2MeshRefiner().process(
        pipeline, source, image, random.randint(0, 0x7FFFFFFF), resolution,
        12, 6.5, 0.05, 4.0, 1, 3.0, 0.20, 3.0, 49152, False, 16,
        0.10, 1.0, 0.0, 0.90, True, max_views, "euler", False, 0.0, 4, 1.0,
    )
    if safe_reconstruction:
        print("Reconstructing compatible CuMesh surface", flush=True)
        rebuilt = nodes.Trellis2ReconstructMesh().process(refined, 1.0, 512)[0]
    else:
        print("Reconstructing clean CuMesh surface", flush=True)
        rebuilt = nodes.Trellis2ReconstructMeshWithQuad().process(
            refined, 1.0, resolution, True, True
        )[0]
    print(f"Simplifying reconstructed mesh to {target_faces:,} faces", flush=True)
    rebuilt = nodes.Trellis2SimplifyMesh().process(rebuilt, target_faces, "Cumesh")[0]
    if repair_holes:
        print("Filling holes with Meshlib", flush=True)
        rebuilt = nodes.Trellis2FillHolesNicelyWithMeshlib().process(rebuilt)[0]
    final_mesh = nodes.Trellis2MeshWithVoxelToTrimesh().process(rebuilt, "90 degrees")[0]
    if texture_views and len(texture_views) > 1:
        textured = _texture_multiview(nodes, pipeline, texture_views, final_mesh, resolution)
    else:
        texture_image = texture_views["front"] if texture_views else image
        textured = _texture(nodes, pipeline, texture_image, final_mesh, resolution)
    _export(textured, output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("spec")
    job = json.loads(parser.parse_args().spec)
    runtime = Path(job["runtime"]).resolve()
    output = Path(job["output_glb"]).resolve()
    nodes = _load_nodes(runtime)
    pipeline = _load_pipeline(nodes, bool(job.get("gpu_first", False)))
    try:
        if job["operation"] == "generate":
            image = _image_tensor(nodes, Path(job["source_image"]))
            _generate(nodes, pipeline, image, output, int(job["resolution"]))
        elif job["operation"] == "generate-multiview":
            views = {direction: Path(path) for direction, path in job["view_images"].items()}
            _generate_multiview(nodes, pipeline, views, output, int(job["resolution"]), int(job["seed"]))
        elif job["operation"] == "refine":
            paths = {direction: Path(path) for direction, path in job.get("view_images", {"front": job["source_image"]}).items()}
            if "front" not in paths or len(paths) > 3 or set(paths) - {"front", "left", "back", "right"}:
                raise ValueError("Refine requires a front image and accepts up to two additional named views.")
            if len(paths) > 1:
                texture_views, image = _multiview_image_tensors(nodes, paths)
            else:
                texture_views = {"front": _image_tensor(nodes, paths["front"])}
                image = texture_views["front"]
            _refine(nodes, pipeline, image, Path(job["input_glb"]), output,
                    int(job["resolution"]), int(job["target_faces"]), bool(job.get("repair_holes")), bool(job.get("safe_reconstruction", False)), texture_views)
        else:
            raise ValueError(f"Unknown TRELLIS.2 operation: {job['operation']}")
    finally:
        try:
            import torch
            del pipeline
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    print("TRELLIS.2 job complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
