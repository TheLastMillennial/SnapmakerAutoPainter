#!/usr/bin/env python3
"""Convert a textured or vertex-colored 3D model into a Snapmaker Orca painted 3MF.
Version 1.2: native 3MF texture2d/texture2dgroup parsing and safe tessellation defaults.

The generated 3MF stores per-triangle Bambu/Orca `paint_color` assignments and,
when enabled, Snapmaker Orca's native `mixed_filament_definitions` ColorMix data.
3MF Core base materials and the 3MF Materials Extension colorgroup are read
natively so triangle-level color IDs are not lost during mesh import.

Typical examples:
  python AutoPainter.py model.glb --filaments "White=#FFFFFF,Black=#111111,Red=#D52B1E,Blue=#174A9A"
  python AutoPainter.py model.obj --texture design.png --projection xz --recommend-colors 4
  python AutoPainter.py colored_model.3mf --recommend-colors 4

Non-3MF coordinates are assumed to be millimetres. 3MF model units are read
from the document and converted automatically. Use --scale for an additional
user-selected scale multiplier.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
# Ensure redirected console output supports Unicode on Windows.
if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import zipfile
import posixpath
from io import BytesIO
from urllib.parse import unquote
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from PIL import Image, ImageColor


SNAPMAKER_ORCA_VERSION = "2.3.5"
BBS_APPLICATION = f"BambuStudio-{SNAPMAKER_ORCA_VERSION}"
MODEL_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
BBS_NS = "http://schemas.bambulab.com/package/2021"
ET.register_namespace("", MODEL_NS)
ET.register_namespace("BambuStudio", BBS_NS)


@dataclass
class MeshRecord:
    name: str
    mesh: trimesh.Trimesh
    builtin_image: Optional[Image.Image]
    uv: Optional[np.ndarray]
    vertex_colors: Optional[np.ndarray]
    face_colors: Optional[np.ndarray]
    flat_color: Optional[np.ndarray]
    # False entries identify faces in material-based 3MF files that had no
    # explicit material reference. They receive the user-selected fallback.
    face_color_mask: Optional[np.ndarray] = None
    # 3MF Materials Extension texture mapping: one UV triplet per source face,
    # plus the referenced texture resource ID for each face.
    face_texture_uv: Optional[np.ndarray] = None
    face_texture_ids: Optional[np.ndarray] = None
    face_texture_images: Optional[dict[str, Image.Image]] = None
    face_texture_tiling: Optional[dict[str, tuple[str, str]]] = None
    face_texture_filters: Optional[dict[str, str]] = None


@dataclass
class Filament:
    name: str
    rgb: np.ndarray
    hex: str


@dataclass
class Mix:
    state_id: int
    rgb: np.ndarray
    hex: str
    first: int  # 1-based physical filament index
    second: int # 1-based physical filament index
    percent_second: int
    name: str


# ---------------------------------------------------------------------------
# Color conversion: sRGB <-> CIE Lab (D65), used for perceptual nearest-color
# mapping. This avoids requiring scikit-image.
# ---------------------------------------------------------------------------


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = np.asarray(rgb, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if rgb.max(initial=0.0) > 1.0:
        rgb = rgb / 255.0
    lin = srgb_to_linear(rgb)
    matrix = np.array(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]],
        dtype=np.float64,
    )
    xyz = lin @ matrix.T
    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz = xyz / white
    delta = 6.0 / 29.0
    threshold = delta ** 3
    f = np.where(xyz > threshold, np.cbrt(xyz), xyz / (3 * delta * delta) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    delta = 6.0 / 29.0

    def invf(t: np.ndarray) -> np.ndarray:
        return np.where(t > delta, t ** 3, 3 * delta * delta * (t - 4.0 / 29.0))

    xyz = np.stack([invf(fx), invf(fy), invf(fz)], axis=-1)
    xyz *= np.array([0.95047, 1.00000, 1.08883])
    inv_matrix = np.array(
        [[ 3.2404542, -1.5371385, -0.4985314],
         [-0.9692660,  1.8760108,  0.0415560],
         [ 0.0556434, -0.2040259,  1.0572252]],
        dtype=np.float64,
    )
    linear = xyz @ inv_matrix.T
    return np.clip(linear_to_srgb(linear), 0.0, 1.0)


def rgb_to_hex(rgb: np.ndarray) -> str:
    vals = np.clip(np.rint(np.asarray(rgb) * 255.0), 0, 255).astype(int)
    return "#%02X%02X%02X" % tuple(vals.tolist())


# ---------------------------------------------------------------------------
# Input loading and color-source detection
# ---------------------------------------------------------------------------


def _as_pil_image(value) -> Optional[Image.Image]:
    if value is None:
        return None
    try:
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        arr = np.asarray(value)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., :3]
            if arr.dtype != np.uint8:
                if np.issubdtype(arr.dtype, np.floating) and arr.max(initial=0) <= 1.0:
                    arr = arr * 255.0
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode="RGB")
    except Exception:
        return None
    return None


def _material_image(mesh: trimesh.Trimesh) -> Optional[Image.Image]:
    visual = mesh.visual
    material = getattr(visual, "material", None)
    if material is None:
        return None
    for attr in ("image", "baseColorTexture", "base_color_texture"):
        image = _as_pil_image(getattr(material, attr, None))
        if image is not None:
            return image
    return None


def _meaningful_color_array(value, expected_length: int) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        arr = np.asarray(value)
        if arr.ndim != 2 or arr.shape[0] != expected_length or arr.shape[1] < 3:
            return None
        rgb = arr[:, :3].astype(np.float64)
        if rgb.max(initial=0.0) <= 1.0:
            rgb *= 255.0
        rgb = np.clip(rgb, 0, 255)
        return rgb
    except Exception:
        return None


def _flat_material_color(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    material = getattr(mesh.visual, "material", None)
    if material is None:
        return None
    for attr in ("baseColorFactor", "diffuse"):
        value = getattr(material, attr, None)
        if value is None:
            continue
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
            if arr.size >= 3:
                rgb = arr[:3]
                if rgb.max(initial=0.0) <= 1.0:
                    rgb *= 255.0
                return np.clip(rgb, 0, 255)
        except Exception:
            pass
    return None


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_3mf_color(value: str) -> np.ndarray:
    """Parse a 3MF #RRGGBB or #RRGGBBAA color to 0..255 RGB."""
    text = value.strip()
    if not text.startswith("#"):
        raise ValueError(f"Invalid 3MF display color: {value!r}")
    text = text[1:]
    if len(text) not in (6, 8):
        raise ValueError(f"Invalid 3MF display color: {value!r}")
    try:
        return np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"Invalid 3MF display color: {value!r}") from exc


def _parse_3mf_transform(value: Optional[str]) -> np.ndarray:
    """Convert a 3MF 12-value transform to a homogeneous 4x4 matrix."""
    matrix = np.eye(4, dtype=np.float64)
    if not value:
        return matrix
    values = [float(part) for part in value.split()]
    if len(values) != 12:
        raise ValueError(f"Invalid 3MF transform (expected 12 values): {value!r}")
    # 3MF stores the 3x4 affine matrix in column-vector form, with the
    # translation in values 9..11.
    matrix[:3, :3] = np.array([
        [values[0], values[3], values[6]],
        [values[1], values[4], values[7]],
        [values[2], values[5], values[8]],
    ], dtype=np.float64)
    matrix[:3, 3] = values[9:12]
    return matrix


def _3mf_unit_to_mm(unit: str) -> float:
    factors = {
        "micron": 0.001,
        "millimeter": 1.0,
        "centimeter": 10.0,
        "inch": 25.4,
        "foot": 304.8,
        "meter": 1000.0,
    }
    try:
        return factors[unit.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported 3MF model unit: {unit!r}") from exc


def _resolve_3mf_texture_part(model_member: str, uri: str, archive_names: set[str]) -> str:
    """Resolve a 3MF texture part URI to its ZIP member name."""
    raw = unquote(uri).replace("\\", "/")
    if raw.startswith("/"):
        candidate = posixpath.normpath(raw.lstrip("/"))
    else:
        candidate = posixpath.normpath(posixpath.join(posixpath.dirname(model_member), raw))
    if candidate in archive_names:
        return candidate
    # ZIP part names are case-sensitive in principle, but tolerate exporters
    # that vary only path capitalization.
    lowered = {name.lower(): name for name in archive_names}
    match = lowered.get(candidate.lower())
    if match:
        return match
    raise RuntimeError(f"3MF texture resource points to missing package part {uri!r} (resolved as {candidate!r}).")


def _load_3mf_texture_image(archive: zipfile.ZipFile, member: str) -> Image.Image:
    try:
        with Image.open(BytesIO(archive.read(member))) as image:
            # 3MF texture alpha is ignored for base-color texture mapping.
            return image.convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"Could not decode embedded 3MF texture {member!r}: {exc}") from exc


def load_3mf_material_records(
    path: Path,
    scale: float,
    unassigned_rgb: np.ndarray,
) -> tuple[list[MeshRecord], int, dict[str, int], int]:
    """Read native 3MF materials and Materials Extension texture mappings.

    Supports Core <basematerials>, Materials Extension <colorgroup>,
    <texture2d>, and <texture2dgroup>. For texture groups, triangle p1/p2/p3
    select three UV coordinates (one for each geometric triangle corner).
    Build/component transforms and model units are applied to the mesh.
    """
    try:
        archive = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f"Could not open 3MF archive '{path}': {exc}") from exc

    with archive:
        archive_names = set(archive.namelist())
        model_member = next((n for n in archive.namelist()
                             if n.lower().replace('\\', '/').endswith('3d/3dmodel.model')), None)
        if model_member is None:
            raise RuntimeError("3MF archive does not contain 3D/3dmodel.model.")
        try:
            root = ET.fromstring(archive.read(model_member))
        except ET.ParseError as exc:
            raise RuntimeError(f"Could not parse 3MF model XML: {exc}") from exc

        unit_factor = _3mf_unit_to_mm(root.attrib.get("unit", "millimeter")) * scale
        resources = next((child for child in root if _xml_local_name(child.tag) == "resources"), None)
        build = next((child for child in root if _xml_local_name(child.tag) == "build"), None)
        if resources is None:
            raise RuntimeError("3MF model is missing its resources element.")

        property_groups: dict[str, tuple[str, list[np.ndarray]]] = {}
        texture_defs: dict[str, dict[str, str]] = {}
        texture_groups: dict[str, dict[str, object]] = {}
        object_nodes: dict[str, ET.Element] = {}

        for child in resources:
            kind = _xml_local_name(child.tag)
            resource_id = child.attrib.get("id")
            if kind == "object":
                object_nodes[resource_id] = child
            elif kind == "basematerials":
                colors = []
                for item in child:
                    if _xml_local_name(item.tag) == "base":
                        display = item.attrib.get("displaycolor")
                        if display:
                            colors.append(_parse_3mf_color(display))
                property_groups[resource_id] = (kind, colors)
            elif kind == "colorgroup":
                colors = []
                for item in child:
                    if _xml_local_name(item.tag) == "color":
                        display = item.attrib.get("color")
                        if display:
                            colors.append(_parse_3mf_color(display))
                property_groups[resource_id] = (kind, colors)
            elif kind == "texture2d":
                texture_defs[resource_id] = {
                    "path": child.attrib["path"],
                    "tilestyleu": child.attrib.get("tilestyleu", "wrap").lower(),
                    "tilestylev": child.attrib.get("tilestylev", "wrap").lower(),
                    "filter": child.attrib.get("filter", "auto").lower(),
                }
            elif kind == "texture2dgroup":
                coords = np.asarray([
                    [float(item.attrib["u"]), float(item.attrib["v"])]
                    for item in child if _xml_local_name(item.tag) == "tex2coord"
                ], dtype=np.float64)
                texture_groups[resource_id] = {
                    "texid": child.attrib["texid"],
                    "coords": coords,
                }

        # Decode only textures actually referenced by a texture2dgroup.
        texture_images: dict[str, Image.Image] = {}
        texture_tiling: dict[str, tuple[str, str]] = {}
        texture_filters: dict[str, str] = {}
        for group in texture_groups.values():
            texid = str(group["texid"])
            if texid not in texture_defs:
                raise RuntimeError(f"3MF texture2dgroup references missing texture2d resource {texid!r}.")
            if texid not in texture_images:
                definition = texture_defs[texid]
                member = _resolve_3mf_texture_part(model_member, definition["path"], archive_names)
                texture_images[texid] = _load_3mf_texture_image(archive, member)
                texture_tiling[texid] = (definition["tilestyleu"], definition["tilestylev"])
                texture_filters[texid] = definition.get("filter", "auto")

    records: list[MeshRecord] = []
    used_color_counts: dict[str, int] = {}
    colored_faces = 0
    unassigned_faces = 0
    fallback = np.asarray(unassigned_rgb, dtype=np.float64).reshape(3)

    def resolve_face_color(tri: ET.Element, obj: ET.Element) -> Optional[np.ndarray]:
        pid = tri.attrib.get("pid", obj.attrib.get("pid"))
        if pid is None:
            return None
        group = property_groups.get(pid)
        if group is None:
            return None
        group_kind, colors = group
        p1_text = tri.attrib.get("p1", obj.attrib.get("pindex"))
        if p1_text is None:
            return None
        try:
            p1 = int(p1_text)
            if p1 < 0:
                return None
            first = colors[p1]
        except (ValueError, IndexError):
            return None
        if group_kind == "colorgroup":
            indices = [p1]
            for attr in ("p2", "p3"):
                value = tri.attrib.get(attr)
                try:
                    indices.append(int(value) if value is not None else p1)
                except ValueError:
                    return None
            try:
                return np.mean([colors[i] for i in indices], axis=0)
            except IndexError:
                return None
        return first

    def resolve_face_texture(tri: ET.Element, obj: ET.Element) -> Optional[tuple[str, np.ndarray]]:
        pid = tri.attrib.get("pid", obj.attrib.get("pid"))
        group = texture_groups.get(pid) if pid is not None else None
        if group is None:
            return None
        coords = group["coords"]
        # In the object-level-property case, pindex supplies the UV index for
        # the whole object. Otherwise p1/p2/p3 map each triangle corner.
        if all(attr not in tri.attrib for attr in ("p1", "p2", "p3")):
            pindex = obj.attrib.get("pindex")
            if pindex is None:
                return None
            index_texts = [pindex, pindex, pindex]
        else:
            p1 = tri.attrib.get("p1", obj.attrib.get("pindex"))
            if p1 is None:
                return None
            # A few real-world exports omit p2/p3 for constant-UV triangles;
            # interpret those missing corner indexes as p1.
            index_texts = [p1, tri.attrib.get("p2", p1), tri.attrib.get("p3", p1)]
        try:
            indices = [int(value) for value in index_texts]
            if min(indices) < 0 or max(indices) >= len(coords):
                return None
            return str(group["texid"]), coords[indices].copy()
        except (TypeError, ValueError, IndexError):
            return None

    def visit_object(object_id: str, parent_transform: np.ndarray, trail: tuple[str, ...]) -> None:
        nonlocal colored_faces, unassigned_faces
        if object_id in trail:
            raise RuntimeError(f"Cycle detected in 3MF component references: {' -> '.join(trail + (object_id,))}")
        obj = object_nodes.get(object_id)
        if obj is None:
            raise RuntimeError(f"3MF references missing object id {object_id!r}.")

        mesh_node = next((child for child in obj if _xml_local_name(child.tag) == "mesh"), None)
        if mesh_node is not None:
            vertices_node = next((child for child in mesh_node if _xml_local_name(child.tag) == "vertices"), None)
            triangles_node = next((child for child in mesh_node if _xml_local_name(child.tag) == "triangles"), None)
            if vertices_node is None or triangles_node is None:
                raise RuntimeError(f"3MF mesh object {object_id} has incomplete mesh data.")
            vertices = np.array([
                [float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])]
                for v in vertices_node if _xml_local_name(v.tag) == "vertex"
            ], dtype=np.float64)
            triangle_nodes = [t for t in triangles_node if _xml_local_name(t.tag) == "triangle"]
            faces = np.array([
                [int(t.attrib["v1"]), int(t.attrib["v2"]), int(t.attrib["v3"])]
                for t in triangle_nodes
            ], dtype=np.int64)
            if len(vertices) == 0 or len(faces) == 0:
                return
            if faces.min() < 0 or faces.max() >= len(vertices):
                raise RuntimeError(f"3MF object {object_id} contains an out-of-range vertex index.")

            face_colors = np.repeat(fallback[None, :], len(faces), axis=0)
            color_mask = np.zeros(len(faces), dtype=bool)
            face_texture_uv = np.full((len(faces), 3, 2), np.nan, dtype=np.float64)
            face_texture_ids = np.full(len(faces), "", dtype=object)
            for face_index, tri in enumerate(triangle_nodes):
                rgb = resolve_face_color(tri, obj)
                if rgb is not None:
                    face_colors[face_index] = rgb
                    color_mask[face_index] = True
                    key = rgb_to_hex(rgb / 255.0)
                    used_color_counts[key] = used_color_counts.get(key, 0) + 1
                    continue
                texture = resolve_face_texture(tri, obj)
                if texture is not None:
                    texid, uv_triplet = texture
                    face_texture_uv[face_index] = uv_triplet
                    face_texture_ids[face_index] = texid

            texture_mask = face_texture_ids != ""
            explicit_mask = color_mask | texture_mask
            colored_faces += int(explicit_mask.sum())
            unassigned_faces += int((~explicit_mask).sum())

            transformed = vertices @ parent_transform[:3, :3].T + parent_transform[:3, 3]
            transformed *= unit_factor
            if np.linalg.det(parent_transform[:3, :3]) < 0:
                faces = faces[:, [0, 2, 1]]
                face_texture_uv = face_texture_uv[:, [0, 2, 1], :]
            mesh = trimesh.Trimesh(vertices=transformed, faces=faces, process=False)
            name = obj.attrib.get("name") or f"3MF_Object_{object_id}"
            has_native_data = bool(np.any(explicit_mask))
            records.append(MeshRecord(
                name=name,
                mesh=mesh,
                builtin_image=None,
                uv=None,
                vertex_colors=None,
                face_colors=face_colors if has_native_data else None,
                flat_color=None,
                face_color_mask=color_mask if has_native_data else None,
                face_texture_uv=face_texture_uv if np.any(texture_mask) else None,
                face_texture_ids=face_texture_ids if np.any(texture_mask) else None,
                face_texture_images=texture_images if np.any(texture_mask) else None,
                face_texture_tiling=texture_tiling if np.any(texture_mask) else None,
                face_texture_filters=texture_filters if np.any(texture_mask) else None,
            ))
            return

        components = next((child for child in obj if _xml_local_name(child.tag) == "components"), None)
        if components is not None:
            for component in components:
                if _xml_local_name(component.tag) != "component":
                    continue
                component_transform = _parse_3mf_transform(component.attrib.get("transform"))
                visit_object(
                    component.attrib["objectid"],
                    parent_transform @ component_transform,
                    trail + (object_id,),
                )

    if build is not None:
        for item in build:
            if _xml_local_name(item.tag) != "item":
                continue
            transform = _parse_3mf_transform(item.attrib.get("transform"))
            visit_object(item.attrib["objectid"], transform, tuple())
    else:
        for object_id, obj in object_nodes.items():
            if any(_xml_local_name(child.tag) == "mesh" for child in obj):
                visit_object(object_id, np.eye(4), tuple())

    if not records:
        raise RuntimeError("No mesh objects referenced by the 3MF build section were found.")
    return records, colored_faces, used_color_counts, unassigned_faces


def load_mesh_records(path: Path, scale: float, unassigned_rgb: Optional[np.ndarray] = None) -> list[MeshRecord]:
    if path.suffix.lower() == ".3mf":
        fallback = np.array([128.0, 128.0, 128.0]) if unassigned_rgb is None else np.asarray(unassigned_rgb, dtype=np.float64)
        try:
            records, colored_count, color_counts, unassigned_count = load_3mf_material_records(path, scale, fallback)
            if colored_count:
                print(f"Detected native 3MF material/color/texture assignments on {colored_count:,} triangle(s).")
                texture_count = sum(
                    int(np.count_nonzero(r.face_texture_ids != ""))
                    for r in records if r.face_texture_ids is not None
                )
                if texture_count:
                    texture_names = sorted({
                        texture_id
                        for r in records if r.face_texture_ids is not None
                        for texture_id in r.face_texture_ids if texture_id
                    })
                    texture_details = []
                    for texture_id in texture_names:
                        image = next(
                            r.face_texture_images[texture_id]
                            for r in records
                            if r.face_texture_images and texture_id in r.face_texture_images
                        )
                        texture_details.append(f"{texture_id} ({image.width}x{image.height})")
                    print(
                        f"Detected embedded 3MF texture mapping on {texture_count:,} triangle(s); "
                        f"texture resource(s): {', '.join(texture_details)}."
                    )
                if color_counts:
                    print("Source face colors:")
                    for color, count in sorted(color_counts.items(), key=lambda item: (-item[1], item[0])):
                        print(f"  {color}: {count:,} triangle(s)")
                if unassigned_count:
                    print(
                        f"  {unassigned_count:,} triangle(s) had no material/texture reference; "
                        f"using --unassigned-color {rgb_to_hex(fallback / 255.0)}."
                    )
                return records
        except Exception as exc:
            print(f"3MF material parser could not use this file ({exc}); trying Trimesh import instead.", file=sys.stderr)

    try:
        loaded = trimesh.load(str(path), force="scene", process=False)
    except Exception as exc:
        raise RuntimeError(f"Could not load model '{path}': {exc}") from exc

    if isinstance(loaded, trimesh.Trimesh):
        scene = trimesh.Scene(loaded)
    elif isinstance(loaded, trimesh.Scene):
        scene = loaded
    else:
        raise RuntimeError(f"Unsupported model content: {type(loaded).__name__}")

    records: list[MeshRecord] = []
    for node in sorted(scene.graph.nodes_geometry, key=str):
        try:
            transform, geom_name = scene.graph.get(node)
            original = scene.geometry[geom_name].copy()
        except Exception:
            continue
        if not isinstance(original, trimesh.Trimesh) or len(original.faces) == 0:
            continue
        if transform is not None:
            original.apply_transform(transform)
        if scale != 1.0:
            original.apply_scale(scale)

        visual = original.visual
        uv = getattr(visual, "uv", None)
        if uv is not None:
            uv = np.asarray(uv, dtype=np.float64)
            if uv.shape != (len(original.vertices), 2):
                uv = None

        builtin_image = _material_image(original)
        vertex_colors = None
        face_colors = None
        if getattr(visual, "kind", None) == "vertex":
            vertex_colors = _meaningful_color_array(getattr(visual, "vertex_colors", None), len(original.vertices))
        elif getattr(visual, "kind", None) == "face":
            face_colors = _meaningful_color_array(getattr(visual, "face_colors", None), len(original.faces))

        flat_color = _flat_material_color(original)
        name = str(original.metadata.get("name") or geom_name or f"Mesh_{len(records) + 1}")
        records.append(MeshRecord(name, original, builtin_image, uv, vertex_colors, face_colors, flat_color))

    if not records:
        raise RuntimeError("No triangle meshes were found in the input file.")
    return records


def load_texture(path: Path) -> Image.Image:
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"Could not open texture image '{path}': {exc}") from exc


# ---------------------------------------------------------------------------
# Surface sampling and optional mesh subdivision
# ---------------------------------------------------------------------------


def barycentric_coordinates(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Barycentric coordinates for points in their corresponding triangles."""
    a = triangles[:, 0, :]
    v0 = triangles[:, 1, :] - a
    v1 = triangles[:, 2, :] - a
    v2 = points - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = d00 * d11 - d01 * d01
    safe = np.where(np.abs(denom) < 1e-20, 1.0, denom)
    v = (d11 * d20 - d01 * d21) / safe
    w = (d00 * d21 - d01 * d20) / safe
    u = 1.0 - v - w
    return np.stack([u, v, w], axis=1)


def sample_image_uv(image: Image.Image, uv: np.ndarray, flip_v: bool) -> np.ndarray:
    arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    h, w = arr.shape[:2]
    u = np.clip(uv[:, 0], 0.0, 1.0)
    v = np.clip(uv[:, 1], 0.0, 1.0)
    x = u * (w - 1)
    yv = 1.0 - v if flip_v else v
    y = yv * (h - 1)

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = (x - x0)[:, None]
    dy = (y - y0)[:, None]

    c00 = arr[y0, x0]
    c10 = arr[y0, x1]
    c01 = arr[y1, x0]
    c11 = arr[y1, x1]
    top = c00 * (1.0 - dx) + c10 * dx
    bottom = c01 * (1.0 - dx) + c11 * dx
    return top * (1.0 - dy) + bottom * dy



def _tile_texture_coordinate(values: np.ndarray, style: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    style = (style or "wrap").lower()
    if style == "wrap":
        return values - np.floor(values)
    if style == "mirror":
        return 1.0 - np.abs(values - 2.0 * np.floor(values / 2.0) - 1.0)
    # clamp and none are both bounded sampling modes here; none does not
    # introduce another repeated tile beyond the image boundary.
    return np.clip(values, 0.0, 1.0)


def sample_3mf_texture_uv(
    image: Image.Image,
    uv: np.ndarray,
    tiling: tuple[str, str] = ("wrap", "wrap"),
    flip_v: bool = False,
    nearest: bool = False,
) -> np.ndarray:
    """Sample a 3MF texture. 3MF UV (0,0) is the image's lower-left corner."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    h, w = arr.shape[:2]
    u = _tile_texture_coordinate(uv[:, 0], tiling[0])
    v = _tile_texture_coordinate(uv[:, 1], tiling[1])
    # Convert lower-left-origin 3MF coordinates into top-left-origin image rows.
    yv = v if flip_v else 1.0 - v
    x = u * (w - 1)
    y = yv * (h - 1)
    if nearest:
        return arr[np.clip(np.rint(y).astype(np.int64), 0, h - 1),
                   np.clip(np.rint(x).astype(np.int64), 0, w - 1)]

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = (x - x0)[:, None]
    dy = (y - y0)[:, None]
    top = arr[y0, x0] * (1.0 - dx) + arr[y0, x1] * dx
    bottom = arr[y1, x0] * (1.0 - dx) + arr[y1, x1] * dx
    return top * (1.0 - dy) + bottom * dy


def choose_projection(records: list[MeshRecord], requested: str) -> str:
    if requested != "auto":
        return requested
    all_vertices = np.vstack([r.mesh.vertices for r in records])
    extents = np.ptp(all_vertices, axis=0)
    choices = {
        "xy": extents[0] * extents[1],
        "xz": extents[0] * extents[2],
        "yz": extents[1] * extents[2],
    }
    return max(choices, key=choices.get)


def sample_planar_projection(
    centroids: np.ndarray,
    image: Image.Image,
    projection: str,
    global_bounds: np.ndarray,
) -> np.ndarray:
    axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[projection]
    u_axis, v_axis = axes
    lo, hi = global_bounds[0], global_bounds[1]
    u_min, u_max = lo[u_axis], hi[u_axis]
    v_min, v_max = lo[v_axis], hi[v_axis]
    span_u = max(float(u_max - u_min), 1e-9)
    span_v = max(float(v_max - v_min), 1e-9)
    width, height = image.size
    # Fit the model's projected bounding rectangle inside the image; this
    # preserves aspect ratio and avoids stretching the artwork.
    scale = max(span_u / max(width - 1, 1), span_v / max(height - 1, 1))
    x = (centroids[:, u_axis] - (u_min + u_max) * 0.5) / scale + (width - 1) * 0.5
    y = ((v_min + v_max) * 0.5 - centroids[:, v_axis]) / scale + (height - 1) * 0.5
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)

    arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    dx = (x - x0)[:, None]
    dy = (y - y0)[:, None]
    top = arr[y0, x0] * (1.0 - dx) + arr[y0, x1] * dx
    bottom = arr[y1, x0] * (1.0 - dx) + arr[y1, x1] * dx
    return top * (1.0 - dy) + bottom * dy


def sample_record(
    record: MeshRecord,
    external_image: Optional[Image.Image],
    projection: str,
    global_bounds: np.ndarray,
    max_edge: float,
    max_faces: int,
    flip_v: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mesh = record.mesh
    original_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    original_faces = np.asarray(mesh.faces, dtype=np.int64)

    if max_edge > 0:
        # subdivide_to_size can allocate an enormous intermediate mesh before
        # the post-subdivision face limit is checked. Estimate the expansion
        # first and stop early rather than risking an out-of-memory kill.
        source_triangles = original_vertices[original_faces]
        longest_edges = np.maximum.reduce((
            np.linalg.norm(source_triangles[:, 1] - source_triangles[:, 0], axis=1),
            np.linalg.norm(source_triangles[:, 2] - source_triangles[:, 1], axis=1),
            np.linalg.norm(source_triangles[:, 0] - source_triangles[:, 2], axis=1),
        ))
        estimated_faces = int(np.sum(np.maximum(1.0, np.ceil((longest_edges / max_edge) ** 2))))
        if estimated_faces > max_faces * 2:
            raise RuntimeError(
                f"Requested --max-edge {max_edge:g} mm may expand '{record.name}' to roughly "
                f"{estimated_faces:,} triangles (limit: {max_faces:,}). This estimate is "
                "intentionally conservative. Increase --max-edge, use --max-edge 0 to retain "
                "the source triangles, or increase --max-faces only if you have sufficient RAM."
            )
        try:
            vertices, faces, parent = trimesh.remesh.subdivide_to_size(
                original_vertices, original_faces, max_edge=max_edge,
                max_iter=10, return_index=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Subdivision failed for '{record.name}'. Try a larger --max-edge value. Details: {exc}"
            ) from exc
    else:
        vertices, faces = original_vertices, original_faces
        parent = np.arange(len(original_faces), dtype=np.int64)

    if len(faces) > max_faces:
        raise RuntimeError(
            f"'{record.name}' expanded to {len(faces):,} triangles, exceeding --max-faces {max_faces:,}. "
            "Increase --max-edge (for example, --max-edge 3) or raise --max-faces."
        )

    tri_xyz = vertices[faces]
    centroids = tri_xyz.mean(axis=1)
    parent_triangles = original_vertices[original_faces[parent]]
    bary = barycentric_coordinates(centroids, parent_triangles)
    areas = 0.5 * np.linalg.norm(
        np.cross(tri_xyz[:, 1] - tri_xyz[:, 0], tri_xyz[:, 2] - tri_xyz[:, 0]), axis=1
    )
    valid = areas > 1e-12
    if not np.all(valid):
        vertices, faces, parent, centroids, bary, areas = (
            vertices, faces[valid], parent[valid], centroids[valid], bary[valid], areas[valid]
        )

    if record.builtin_image is not None and record.uv is not None:
        face_uv = record.uv[original_faces[parent]]
        uv_at_centroid = np.einsum("ij,ijk->ik", bary, face_uv)
        colors = sample_image_uv(record.builtin_image, uv_at_centroid, flip_v)
    elif record.vertex_colors is not None:
        face_vertex_colors = record.vertex_colors[original_faces[parent]]
        colors = np.einsum("ij,ijk->ik", bary, face_vertex_colors)
    elif record.face_texture_uv is not None and record.face_texture_ids is not None:
        # Start with source flat colors / fallback, then sample each embedded
        # 3MF texture group at the subdivided triangle's barycentric centroid.
        colors = record.face_colors[parent].copy() if record.face_colors is not None else np.zeros((len(faces), 3), dtype=np.float64)
        child_texture_ids = record.face_texture_ids[parent]
        for texture_id in np.unique(child_texture_ids):
            if not texture_id:
                continue
            child_mask = child_texture_ids == texture_id
            texture_image = record.face_texture_images[texture_id]
            face_uv = record.face_texture_uv[parent[child_mask]]
            uv_at_centroid = np.einsum("ij,ijk->ik", bary[child_mask], face_uv)
            tiling = record.face_texture_tiling.get(texture_id, ("wrap", "wrap"))
            texture_def_filter = (record.face_texture_filters or {}).get(texture_id, "auto")
            # auto/linear use bilinear interpolation; nearest follows the
            # explicit 3MF texture resource setting.
            colors[child_mask] = sample_3mf_texture_uv(
                texture_image, uv_at_centroid, tiling, flip_v,
                nearest=(texture_def_filter == "nearest"),
            )
        if record.face_color_mask is not None and external_image is not None:
            missing = ~(record.face_color_mask[parent] | (child_texture_ids != ""))
            if np.any(missing):
                external_colors = sample_planar_projection(centroids, external_image, projection, global_bounds)
                colors[missing] = external_colors[missing]
    elif record.face_colors is not None:
        colors = record.face_colors[parent].copy()
        if record.face_color_mask is not None and external_image is not None:
            missing = ~record.face_color_mask[parent]
            if np.any(missing):
                if record.uv is not None:
                    face_uv = record.uv[original_faces[parent]]
                    uv_at_centroid = np.einsum("ij,ijk->ik", bary, face_uv)
                    external_colors = sample_image_uv(external_image, uv_at_centroid, flip_v)
                else:
                    external_colors = sample_planar_projection(centroids, external_image, projection, global_bounds)
                colors[missing] = external_colors[missing]
    elif record.flat_color is not None:
        colors = np.repeat(record.flat_color[None, :], len(faces), axis=0)
    elif external_image is not None:
        if record.uv is not None:
            face_uv = record.uv[original_faces[parent]]
            uv_at_centroid = np.einsum("ij,ijk->ik", bary, face_uv)
            colors = sample_image_uv(external_image, uv_at_centroid, flip_v)
        else:
            colors = sample_planar_projection(centroids, external_image, projection, global_bounds)
    else:
        raise RuntimeError(f"No usable color/texture data was found for mesh '{record.name}'.")

    # subdivide_to_size returns triangle soup. Weld coincident coordinates again
    # so neighboring triangles share vertices in the exported printable mesh.
    unique, inverse = trimesh.grouping.unique_rows(vertices, digits=8, keep_order=True)
    vertices = vertices[unique]
    faces = inverse[faces]
    return vertices, faces, np.clip(colors[:, :3], 0, 255), areas


# ---------------------------------------------------------------------------
# Filament palette, recommended colors, and Snapmaker ColorMix definitions
# ---------------------------------------------------------------------------


def parse_filaments(value: str) -> list[Filament]:
    items = [part.strip() for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("No filament colors were supplied.")
    if len(items) > 4:
        raise ValueError("Snapmaker U1 has four toolheads; provide no more than four physical filament colors.")
    filaments: list[Filament] = []
    for index, item in enumerate(items, 1):
        if "=" in item:
            name, color_text = item.rsplit("=", 1)
            name = name.strip() or f"T{index}"
        else:
            name, color_text = f"T{index}", item
        try:
            rgb8 = ImageColor.getrgb(color_text.strip())[:3]
        except ValueError as exc:
            raise ValueError(f"Could not parse filament color '{color_text}'. Use #RRGGBB or a CSS color name.") from exc
        rgb = np.asarray(rgb8, dtype=np.float64)
        filaments.append(Filament(name, rgb, rgb_to_hex(rgb / 255.0)))
    return filaments


def weighted_kmeans(colors_rgb: np.ndarray, weights: np.ndarray, k: int, seed: int) -> np.ndarray:
    if len(colors_rgb) == 0:
        raise ValueError("There are no surface colors to analyze.")
    # Collapse identical sampled colors before initializing clusters. This avoids
    # recommending several identical spools for a flat-color or near-monochrome model.
    colors_u8 = np.clip(np.rint(colors_rgb), 0, 255).astype(np.uint8)
    unique_rgb, inverse = np.unique(colors_u8, axis=0, return_inverse=True)
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    unique_weights = np.bincount(inverse, weights=weights, minlength=len(unique_rgb))
    k = max(1, min(int(k), len(unique_rgb)))
    points = rgb_to_lab(unique_rgb.astype(np.float64))
    weights = np.maximum(unique_weights, 1e-12)
    rng = np.random.default_rng(seed)

    # Weighted k-means++ initialization.
    centers = np.empty((k, 3), dtype=np.float64)
    first = int(rng.choice(len(points), p=weights / weights.sum()))
    centers[0] = points[first]
    closest = np.sum((points - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        probabilities = weights * np.maximum(closest, 1e-12)
        probabilities /= probabilities.sum()
        idx = int(rng.choice(len(points), p=probabilities))
        centers[i] = points[idx]
        closest = np.minimum(closest, np.sum((points - centers[i]) ** 2, axis=1))

    for _ in range(35):
        distances = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)
        new_centers = centers.copy()
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_centers[j] = np.average(points[mask], axis=0, weights=weights[mask])
            else:
                # Re-seed an empty cluster at the currently worst represented point.
                errors = distances.min(axis=1) * weights
                new_centers[j] = points[int(np.argmax(errors))]
        if np.max(np.abs(new_centers - centers)) < 0.05:
            centers = new_centers
            break
        centers = new_centers

    # Order clusters by represented surface area, largest first.
    distances = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1)
    mass = np.array([weights[labels == j].sum() for j in range(k)])
    centers = centers[np.argsort(mass)[::-1]]
    return np.clip(lab_to_rgb(centers), 0.0, 1.0) * 255.0


def blend_rgb_yule_nielsen(first_rgb: np.ndarray, second_rgb: np.ndarray, percent_second: int) -> np.ndarray:
    """Approximate a two-filament ColorMix color (n=2 Yule-Nielsen preview)."""
    ratio_b = percent_second / 100.0
    ratio_a = 1.0 - ratio_b
    a = srgb_to_linear(np.asarray(first_rgb, dtype=np.float64) / 255.0)
    b = srgb_to_linear(np.asarray(second_rgb, dtype=np.float64) / 255.0)
    mixed_linear = (ratio_a * np.sqrt(a) + ratio_b * np.sqrt(b)) ** 2
    return np.clip(linear_to_srgb(mixed_linear), 0.0, 1.0) * 255.0


def create_mixes(filaments: list[Filament], max_mixes: int, enabled: bool) -> list[Mix]:
    if not enabled or len(filaments) < 2 or max_mixes <= 0:
        return []
    mixes: list[Mix] = []
    seen_lab: list[np.ndarray] = []
    for i in range(len(filaments)):
        for j in range(i + 1, len(filaments)):
            for pct in (25, 33, 50, 66, 75):
                rgb = blend_rgb_yule_nielsen(filaments[i].rgb, filaments[j].rgb, pct)
                lab = rgb_to_lab(rgb / 255.0)
                # Avoid duplicate entries (e.g. blends of nearly identical spools).
                if seen_lab and min(float(np.linalg.norm(lab - previous)) for previous in seen_lab) < 1.2:
                    continue
                seen_lab.append(lab)
                mixes.append(
                    Mix(
                        state_id=len(filaments) + len(mixes) + 1,
                        rgb=rgb,
                        hex=rgb_to_hex(rgb / 255.0),
                        first=i + 1,
                        second=j + 1,
                        percent_second=pct,
                        name=f"{filaments[i].name}/{filaments[j].name} ({pct}% of {filaments[j].name})",
                    )
                )
                if len(mixes) >= max_mixes:
                    return mixes
    return mixes


def nearest_palette_states(face_rgb: np.ndarray, palette_rgb: np.ndarray, candidate_states: np.ndarray) -> np.ndarray:
    face_lab = rgb_to_lab(face_rgb)
    palette_lab = rgb_to_lab(palette_rgb)
    labels = np.empty(len(face_lab), dtype=np.int32)
    batch = 50_000
    for start in range(0, len(face_lab), batch):
        chunk = face_lab[start:start + batch]
        d = np.sum((chunk[:, None, :] - palette_lab[None, :, :]) ** 2, axis=2)
        labels[start:start + len(chunk)] = candidate_states[np.argmin(d, axis=1)]
    return labels


def load_filament_inventory(path: Path) -> list[Filament]:
    """Load saved physical spools from a JSON inventory file.

    Accepted formats are either a list of {name, hex} objects, or an object
    containing a `filaments` list. Optional brand/material fields are ignored
    by the color optimizer but are retained by the UI's inventory editor.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Could not read filament inventory '{path}': {exc}") from exc
    items = data.get("filaments", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("Filament inventory JSON must contain a list of filaments.")
    result: list[Filament] = []
    seen: set[str] = set()
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or f"Filament {index}").strip()
        color_text = str(item.get("hex") or item.get("color") or "").strip()
        if not color_text:
            continue
        try:
            rgb8 = ImageColor.getrgb(color_text)[:3]
        except ValueError:
            continue
        rgb = np.asarray(rgb8, dtype=np.float64)
        hex_value = rgb_to_hex(rgb / 255.0)
        if hex_value in seen:
            continue
        seen.add(hex_value)
        result.append(Filament(name, rgb, hex_value))
    if not result:
        raise ValueError(f"No valid filament colors were found in '{path}'. Add entries with a name and HEX color.")
    return result


def _weighted_palette_error(points_lab: np.ndarray, weights: np.ndarray, palette_lab: np.ndarray) -> float:
    """Area-weighted mean squared CIE76 distance to the best available color."""
    total = 0.0
    weight_total = float(np.sum(weights))
    batch = 4096
    for start in range(0, len(points_lab), batch):
        chunk = points_lab[start:start + batch]
        distances = np.sum((chunk[:, None, :] - palette_lab[None, :, :]) ** 2, axis=2)
        best = np.min(distances, axis=1)
        total += float(np.dot(best, weights[start:start + len(best)]))
    return total / max(weight_total, 1e-12)


def select_best_inventory_filaments(
    inventory: list[Filament], sampled_colors: np.ndarray, areas: np.ndarray,
    count: int, max_mixes: int, mixes_enabled: bool,
) -> list[Filament]:
    """Greedily select a physical spool subset that best represents the model.

    At each step, test each remaining inventory spool together with virtual
    ColorMix colors generated from the candidate set. Score is weighted by
    triangle surface area, using the same CIE Lab distance as final mapping.
    """
    if not inventory:
        raise ValueError("Your filament inventory is empty. Add filaments in Manage Filaments first.")
    if count < 1 or count > 4:
        raise ValueError("The number of physical filaments must be between 1 and 4.")
    count = min(count, len(inventory))

    # Collapse repeated sampled colors while preserving their combined surface area.
    rgb8 = np.clip(np.rint(sampled_colors), 0, 255).astype(np.uint8)
    unique_rgb, inverse = np.unique(rgb8, axis=0, return_inverse=True)
    weights = np.bincount(inverse, weights=np.maximum(areas, 1e-12), minlength=len(unique_rgb))
    points_lab = rgb_to_lab(unique_rgb.astype(np.float64))

    selected: list[Filament] = []
    remaining = list(inventory)
    for slot in range(count):
        best_filament = None
        best_score = float("inf")
        for candidate in remaining:
            trial = selected + [candidate]
            mixes = create_mixes(trial, max_mixes, enabled=mixes_enabled)
            palette_rgb = np.vstack([f.rgb for f in trial] + [m.rgb for m in mixes])
            palette_lab = rgb_to_lab(palette_rgb)
            score = _weighted_palette_error(points_lab, weights, palette_lab)
            if score < best_score:
                best_score = score
                best_filament = candidate
        if best_filament is None:
            break
        selected.append(best_filament)
        remaining.remove(best_filament)
        print(f"  Inventory selection {slot + 1}/{count}: {best_filament.name} {best_filament.hex} (weighted ΔE²={best_score:.1f})")
    if not selected:
        raise ValueError("Could not select any filaments from the inventory.")
    return selected


# ---------------------------------------------------------------------------
# Snapmaker/Bambu-style 3MF export
# ---------------------------------------------------------------------------


def encode_bbs_paint_leaf(state: int) -> str:
    """Encode a single paint state using the BBS/Orca paint_color nibble format."""
    if state < 1:
        raise ValueError("Paint states are 1-based and must be positive.")
    nibbles: list[int]
    if state <= 2:
        nibbles = [state << 2]
    else:
        nibbles = [0xC]
        value = state - 3
        while value >= 15:
            nibbles.append(15)
            value -= 15
        nibbles.append(value)
    return "".join(format(n, "X") for n in reversed(nibbles))


def xml_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&apos;"))


def build_project_settings(filaments: list[Filament], mixes: list[Mix]) -> str:
    # Intentionally limited to project-level filament/color-mixing fields.
    # Do not write printer, machine G-code, extrusion mode, or process settings;
    # those must continue to come from the user's selected Snapmaker U1 profile.
    data = {
        "version": SNAPMAKER_ORCA_VERSION,
        "from": "project",
        "filament_colour": [f.hex for f in filaments],
    }
    if mixes:
        rows = []
        for index, mix in enumerate(mixes, 1):
            # Snapmaker Orca 2.3.5 Full Spectrum schema. The mixed-filament ID
            # is physical_count + row_index; rows must remain enabled and ordered.
            rows.append(
                f"{mix.first},{mix.second},1,1,{mix.percent_second},0,g,w,m2,"
                f"z0,xa0,xb0,d0,o0,u{index},cm0"
            )
        data["mixed_filament_definitions"] = ";".join(rows)
    return json.dumps(data, indent=2)


def build_model_settings(object_name: str) -> str:
    name = xml_escape(object_name)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config>\n'
        ' <object id="1">\n'
        f'  <metadata key="name" value="{name}"/>\n'
        '  <metadata key="extruder" value="1"/>\n'
        '  <part id="1" subtype="normal_part">\n'
        f'   <metadata key="name" value="{name}"/>\n'
        '   <metadata key="extruder" value="1"/>\n'
        '   <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
        '   <mesh_stat edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n'
        '  </part>\n'
        ' </object>\n'
        '</config>\n'
    )


def write_3mf(
    output_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    states: np.ndarray,
    object_name: str,
    filaments: list[Filament],
    mixes: list[Mix],
) -> None:
    if len(faces) != len(states):
        raise ValueError("Face count and paint-state count do not match.")

    name = xml_escape(object_name)
    model_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{MODEL_NS}" xmlns:BambuStudio="{BBS_NS}">\n',
        f' <metadata name="Application">{BBS_APPLICATION}</metadata>\n',
        ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n',
        ' <metadata name="Generator">SnapmakerAutoPainter-1.3</metadata>\n',
        f' <metadata name="Title">{name}</metadata>\n',
        ' <resources>\n',
        f'  <object id="1" type="model" name="{name}">\n',
        '   <mesh>\n',
        '    <vertices>\n',
    ]

    # The XML is assembled in chunks to avoid a giant intermediate string.
    for x, y, z in vertices:
        model_lines.append(f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>\n')
    model_lines.extend(['    </vertices>\n', '    <triangles>\n'])
    for face, state in zip(faces, states):
        v1, v2, v3 = (int(v) for v in face)
        model_lines.append(
            f'     <triangle v1="{v1}" v2="{v2}" v3="{v3}" paint_color="{encode_bbs_paint_leaf(int(state))}"/>\n'
        )
    model_lines.extend([
        '    </triangles>\n',
        '   </mesh>\n',
        '  </object>\n',
        ' </resources>\n',
        ' <build>\n',
        '  <item objectid="1" printable="1"/>\n',
        ' </build>\n',
        '</model>\n',
    ])

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        ' <Default Extension="config" ContentType="text/plain"/>\n'
        '</Types>\n'
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("3D/3dmodel.model", "".join(model_lines))
        archive.writestr("Metadata/model_settings.config", build_model_settings(object_name))
        archive.writestr("Metadata/project_settings.config", build_project_settings(filaments, mixes))

    verify_3mf(output_path, len(faces), len(filaments), len(mixes))


def verify_3mf(path: Path, expected_faces: int, physical_count: int, mix_count: int) -> None:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            required = {
                "[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model",
                "Metadata/model_settings.config", "Metadata/project_settings.config",
            }
            missing = required.difference(archive.namelist())
            if missing:
                raise RuntimeError(f"Generated 3MF is missing package members: {sorted(missing)}")
            root = ET.fromstring(archive.read("3D/3dmodel.model"))
            triangles = [node for node in root.iter() if node.tag.endswith("}triangle")]
            if len(triangles) != expected_faces:
                raise RuntimeError("Generated 3MF triangle count did not pass validation.")
            if any("paint_color" not in tri.attrib for tri in triangles):
                raise RuntimeError("At least one triangle is missing its paint_color assignment.")
            settings = json.loads(archive.read("Metadata/project_settings.config"))
            if len(settings.get("filament_colour", [])) != physical_count:
                raise RuntimeError("Generated project settings contain an unexpected physical filament count.")
            if mix_count and not settings.get("mixed_filament_definitions"):
                raise RuntimeError("ColorMix definitions were not written to the project settings.")
            forbidden_profile_keys = {
                "layer_gcode", "before_layer_change_gcode", "machine_start_gcode",
                "machine_end_gcode", "use_relative_e_distances", "gcode_flavor",
            }
            if forbidden_profile_keys.intersection(settings):
                raise RuntimeError("Project settings unexpectedly contain printer/G-code profile overrides.")
    except zipfile.BadZipFile as exc:
        raise RuntimeError("Generated output is not a valid ZIP/3MF archive.") from exc


# ---------------------------------------------------------------------------
# CLI and interactive input
# ---------------------------------------------------------------------------


def prompt_texture_if_needed(args, required: bool) -> Optional[Image.Image]:
    if args.texture:
        return load_texture(Path(args.texture).expanduser())
    if not required:
        return None
    if args.no_prompt:
        raise RuntimeError(
            "The model has meshes without usable color data. Supply --texture image.png, "
            "or run interactively so the script can ask for a texture path."
        )
    value = input("No built-in texture/color data was found for part of the model. Texture image path: ").strip().strip('"')
    if not value:
        raise RuntimeError("A texture image is required for this model.")
    return load_texture(Path(value).expanduser())


def choose_filaments(args, sampled_colors: np.ndarray, areas: np.ndarray) -> list[Filament]:
    if args.filament_library:
        inventory = load_filament_inventory(Path(args.filament_library).expanduser())
        count = args.inventory_count if args.inventory_count is not None else min(4, len(inventory))
        print(f"Loaded {len(inventory)} unique filament color(s) from inventory.")
        return select_best_inventory_filaments(
            inventory, sampled_colors, areas, count, args.max_mixes, mixes_enabled=not args.no_mixes
        )
    if args.filaments:
        return parse_filaments(args.filaments)

    if args.recommend_colors is not None:
        n = args.recommend_colors
    else:
        if args.no_prompt:
            raise RuntimeError("Supply --filaments 'White=#FFFFFF,...' or --recommend-colors N.")
        print("\nFilament palette:")
        print("  1) Enter the actual physical spool colors loaded in the Snapmaker U1 (up to 4).")
        print("  2) Recommend a physical palette from the model's sampled colors (1 to 4 colors).")
        choice = input("Select 1 or 2 [1]: ").strip() or "1"
        if choice == "1":
            values = input("Enter spool colors, e.g. White=#FFFFFF,Black=#111111,Red=#D52B1E: ").strip()
            return parse_filaments(values)
        if choice == "2":
            raw_n = input("How many physical filament colors should be recommended? [4]: ").strip() or "4"
            try:
                n = int(raw_n)
            except ValueError as exc:
                raise ValueError("The number of recommended colors must be an integer.") from exc
        else:
            raise ValueError("Choose 1 or 2.")

    if n < 1 or n > 4:
        raise ValueError("--recommend-colors must be between 1 and 4 for the four-toolhead Snapmaker U1.")
    recommended = weighted_kmeans(sampled_colors, areas, n, args.seed)
    filaments = [
        Filament(f"Recommended T{i + 1}", rgb, rgb_to_hex(rgb / 255.0))
        for i, rgb in enumerate(recommended)
    ]
    print("\nRecommended physical filament colors (largest color coverage first):")
    for i, filament in enumerate(filaments, 1):
        print(f"  T{i}: {filament.hex}  ({filament.name})")
    print("These are target colors, not specific retail filament SKUs. Use colors you can actually load, or rerun with --filaments.")
    return filaments


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a textured/colored 3D mesh into a Snapmaker Orca painted multi-color 3MF."
    )
    parser.add_argument("input", nargs="?", help="Input model (.obj, .glb/.gltf, .ply, .stl, .3mf, etc.).")
    parser.add_argument("-o", "--output", help="Output 3MF path. Defaults to <input>_snapmaker_painted.3mf.")
    parser.add_argument("--texture", help="External texture image to use when model color data is absent or when filling unassigned 3MF faces.")
    parser.add_argument("--unassigned-color", default="#808080",
                        help="Fallback color for 3MF triangles without a material reference (default: #808080). An external --texture overrides these faces where possible.")
    parser.add_argument("--projection", choices=("auto", "xy", "xz", "yz"), default="auto",
                        help="Planar projection for external images on meshes without UVs (default: auto).")
    parser.add_argument("--flip-v", action="store_true",
                        help="Flip the V coordinate when sampling UV textures (useful for some OBJ files).")
    palette = parser.add_mutually_exclusive_group()
    palette.add_argument("--filaments", help="Physical spool colors, e.g. 'White=#FFFFFF,Black=#111111,Red=#D52B1E'. Up to 4.")
    palette.add_argument("--recommend-colors", "--num-colors", dest="recommend_colors", type=int,
                         help="Recommend this many physical filament colors from the model (1-4).")
    palette.add_argument("--filament-library", help="JSON file containing saved physical filaments; choose the best subset for this model.")
    parser.add_argument("--inventory-count", type=int, default=None,
                        help="Number of physical filaments to select from --filament-library (1-4; default: up to 4).")
    parser.add_argument("--no-mixes", action="store_true", help="Do not create Snapmaker ColorMix virtual filaments.")
    parser.add_argument("--max-mixes", type=int, default=18,
                        help="Maximum number of ColorMix definitions to create (default: 18).")
    parser.add_argument("--max-edge", type=float, default=None,
                        help="Subdivide triangles until their edges are about this many mm or smaller; 0 disables subdivision. Default: 0 for models with native 3MF face/texture assignments (to preserve their existing tessellation), otherwise 1.5 mm.")
    parser.add_argument("--max-faces", type=int, default=750_000,
                        help="Maximum triangles per input mesh after subdivision (default: 750000).")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Additional scale multiplier (default: 1.0; 3MF model units are converted automatically).")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for recommended palette generation.")
    parser.add_argument("--no-prompt", action="store_true", help="Fail instead of prompting for missing texture/palette input.")
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()

    if not args.input:
        if args.no_prompt:
            parser.error("input model path is required when --no-prompt is set")
        args.input = input("Input 3D model path: ").strip().strip('"')
        if not args.input:
            parser.error("input model path is required")

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")
    if args.max_edge is not None and args.max_edge < 0:
        parser.error("--max-edge cannot be negative")
    if args.max_faces < 1:
        parser.error("--max-faces must be at least 1")
    if args.max_mixes < 0:
        parser.error("--max-mixes cannot be negative")
    if args.inventory_count is not None and not 1 <= args.inventory_count <= 4:
        parser.error("--inventory-count must be between 1 and 4")
    if args.scale <= 0:
        parser.error("--scale must be greater than zero")

    output_path = Path(args.output).expanduser().resolve() if args.output else input_path.with_name(input_path.stem + "_snapmaker_painted.3mf")

    print(f"Loading: {input_path}")
    try:
        unassigned_rgb = np.asarray(ImageColor.getrgb(args.unassigned_color)[:3], dtype=np.float64)
    except ValueError as exc:
        parser.error(f"invalid --unassigned-color {args.unassigned_color!r}; use #RRGGBB or a CSS color name")
    records = load_mesh_records(input_path, args.scale, unassigned_rgb)
    print(f"Found {len(records)} mesh object(s).")

    if args.max_edge is None:
        has_native_face_assignments = any(
            r.face_texture_uv is not None or r.face_colors is not None or r.vertex_colors is not None
            for r in records
        )
        max_edge = 0.0 if has_native_face_assignments else 1.5
        if has_native_face_assignments:
            print("Automatic subdivision: disabled because the 3MF already contains per-face material/texture assignments.")
        else:
            print("Automatic subdivision: 1.5 mm (default for models without native per-face assignments).")
    else:
        max_edge = float(args.max_edge)

    bounds_min = np.min(np.vstack([r.mesh.bounds[0] for r in records]), axis=0)
    bounds_max = np.max(np.vstack([r.mesh.bounds[1] for r in records]), axis=0)
    global_bounds = np.stack([bounds_min, bounds_max])
    dimensions = bounds_max - bounds_min
    print("Model bounds (mm, after --scale): " + " x ".join(f"{v:.2f}" for v in dimensions))

    needs_external = False
    for record in records:
        if (record.builtin_image is not None and record.uv is not None) or record.vertex_colors is not None or record.flat_color is not None:
            continue
        coverage = np.zeros(len(record.mesh.faces), dtype=bool)
        if record.face_colors is not None:
            if record.face_color_mask is None:
                coverage[:] = True
            else:
                coverage |= record.face_color_mask
        if record.face_texture_ids is not None:
            coverage |= record.face_texture_ids != ""
        if not np.all(coverage):
            needs_external = True
            break
    external_image = prompt_texture_if_needed(args, needs_external)
    projection = choose_projection(records, args.projection)
    if external_image is not None:
        print(f"External texture: {external_image.size[0]} x {external_image.size[1]} px; projection={projection} where UVs are not available.")

    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    all_areas: list[np.ndarray] = []
    vertex_offset = 0
    total_faces = 0

    for idx, record in enumerate(records, 1):
        print(f"Sampling mesh {idx}/{len(records)}: {record.name}")
        vertices, faces, colors, areas = sample_record(
            record, external_image, projection, global_bounds,
            max_edge, args.max_faces, args.flip_v,
        )
        all_vertices.append(vertices)
        all_faces.append(faces + vertex_offset)
        all_colors.append(colors)
        all_areas.append(areas)
        vertex_offset += len(vertices)
        total_faces += len(faces)
        print(f"  {len(faces):,} triangles sampled")

    vertices = np.vstack(all_vertices).astype(np.float64, copy=False)
    faces = np.vstack(all_faces).astype(np.int64, copy=False)
    face_colors = np.vstack(all_colors).astype(np.float64, copy=False)
    face_areas = np.concatenate(all_areas).astype(np.float64, copy=False)
    if total_faces == 0:
        raise RuntimeError("No printable triangles remained after removing degenerate faces.")

    filaments = choose_filaments(args, face_colors, face_areas)
    mixes = create_mixes(filaments, args.max_mixes, enabled=not args.no_mixes)

    candidate_rgb = [f.rgb for f in filaments] + [m.rgb for m in mixes]
    candidate_states = np.array(
        list(range(1, len(filaments) + 1)) + [m.state_id for m in mixes],
        dtype=np.int32,
    )
    palette_rgb = np.vstack(candidate_rgb)
    print(f"\nMapping {total_faces:,} triangles to {len(filaments)} physical filament(s) and {len(mixes)} ColorMix color(s)...")
    states = nearest_palette_states(face_colors, palette_rgb, candidate_states)

    print("\nFilament assignments:")
    state_to_name = {i + 1: f"T{i + 1} {f.name} {f.hex}" for i, f in enumerate(filaments)}
    state_to_name.update({m.state_id: f"Mix {m.name} {m.hex}" for m in mixes})
    state_counts = dict(zip(*np.unique(states, return_counts=True)))
    for state in sorted(state_counts):
        pct = 100.0 * state_counts[state] / len(states)
        print(f"  {state:>2}: {state_to_name.get(int(state), 'Unknown')} — {state_counts[state]:,} faces ({pct:.1f}%)")

    print(f"\nWriting 3MF: {output_path}")
    write_3mf(
        output_path, vertices, faces, states,
        object_name=input_path.stem,
        filaments=filaments,
        mixes=mixes,
    )
    print(f"Done. Validated {total_faces:,} painted triangles in the 3MF archive.")
    print("\nIn Snapmaker Orca, use File > Open Project (not geometry-only import) so the filament colors and ColorMix definitions load.")
    print("Confirm the U1 printer profile and map each physical project filament to the spool in the corresponding toolhead before slicing.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
