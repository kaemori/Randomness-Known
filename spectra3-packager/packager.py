import argparse
import ast
import shutil
import textwrap
import base64
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from cparser.csfunc import getfunc, getfunc_as_py
from cparser.structure_shorthand import structure_shorthand
from cparser.splitter import nullify_branches

from structures import build_structure_package, get_resource_set, initialize

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT
SPECTRA3_DIR = ROOT.parent / "spectra3" / "static" / "py"

TERRAIN_SCRIPT_PATH = OUTPUT_DIR / "terrgen.py"
STRUCTURE_PACKAGE_PATH = OUTPUT_DIR / "structures.pkg"

SOURCE_PATCHES = {
    "WorldGenerateTerrain": (
        (
            "utils_create('Special/marbleBackground', BlockToWorldPos(Vector2Int(num16, num17)), xs_value() * 360.0)",
            "xs_value()",
        ),
        (
            "iceMap.GetPixelBilinear(i / width, num34 / height)",
            "iceMap[i, num34]",
        ),
        ("pixelBilinear.r", "pixelBilinear[0]"),
        ("pixelBilinear.g", "pixelBilinear[1]"),
        ("pixelBilinear.b", "pixelBilinear[2]"),
        (
            "pixelBilinear == Color.green",
            "pixelBilinear[0] == 0.0 and pixelBilinear[1] == 1.0 and pixelBilinear[2] == 0.0",
        ),
        ("OverrideSceneType.Tutorial", 'float("nan")'),
        ("OverrideSceneType.Debug", 'float("nan")'),
    ),
    "WorldGenerateStructures": (("OverrideSceneType.None", "None"),),
    "PlaceCrystals": (("array.Length", "len(array)"),),
    "WorldPlaceEntities": (
        ("OverrideSceneType.None", "None"),
        ("OverrideSceneType.Debug", 'float("nan")'),
        ("Physics2D.", "EntityPhysics2D."),
    ),
    "GenerateOres": (
        ("def GenerateOres(forceTitanium):", "def GenerateOres(forceTitanium=False):"),
    ),
}

SIMPLE_FUNCTIONS = (
    "PlaceCrystals",
    "GenerateOres",
    "GenerateTree",
    "GenerateBigMushroom",
    "GenerateDropCapsules",
    "WorldPlaceEntities",
)

NEEDS_STRUCTURE_SHORTHAND = ("WorldGenerateStructures", "GenerateDropCapsules")
POD_FUNCTIONS = ("GenerateCollapsedPods", "GenerateLifePods")
DYNAMIC_ENTITY_RESOURCES = (
    "BloodCrystal",
    "SoothingCrystal",
    "ReliefCrystal",
    "TurbulentCrystal",
    "OxygenCrystal",
    "EmissiveCrystal",
    "DigestionCrystal",
)


def _validate_python(source, name):
    try:
        ast.parse(source, filename=name)
    except SyntaxError as exc:
        raise ValueError(f"Invalid generated Python for {name}: {exc}") from exc


def _apply_patches(source, function_name):
    for old, new in SOURCE_PATCHES.get(function_name, ()):
        source = source.replace(old, new)
    return source


def _extract_function(function_name, as_func=True):
    source = getfunc_as_py("WorldGeneration", function_name, as_func=as_func)
    return _apply_patches(source, function_name)


def extract_terrain():
    terrain_source = _extract_function("WorldGenerateTerrain")
    _validate_python(terrain_source, "WorldGenerateTerrain")
    return terrain_source


def extract_functions():
    raw_sources = {name: _extract_function(name) for name in SIMPLE_FUNCTIONS}
    raw_structure_source = _extract_function("WorldGenerateStructures")
    raw_sources["WorldGenerateStructures"] = structure_shorthand(raw_structure_source)

    for name, source in raw_sources.items():
        if name in NEEDS_STRUCTURE_SHORTHAND and name != "WorldGenerateStructures":
            source = structure_shorthand(source)
            raw_sources[name] = source
        _validate_python(source, name)

    return raw_structure_source, raw_sources


def collect_structure_resources(terrain_source, raw_structure_source, raw_sources):
    pod_source = "\n".join(getfunc("WorldGeneration", name) for name in POD_FUNCTIONS)
    scanned_sources = [
        terrain_source,
        raw_structure_source,
        getfunc("WorldGeneration", "WorldPlaceEntities"),
    ]
    scanned_sources += [
        src for name, src in raw_sources.items() if name != "WorldGenerateStructures"
    ]
    scanned_sources.append(pod_source)
    return get_resource_set("\n".join(scanned_sources)).union(DYNAMIC_ENTITY_RESOURCES)


def load_ice_map(casproject_path):
    ice_map_path = casproject_path / "Assets" / "Texture2D" / "icemap.png"
    if not ice_map_path.is_file():
        raise FileNotFoundError(
            f"Required ice biome texture is missing: {ice_map_path}"
        )
    with Image.open(ice_map_path) as image:
        image = image.convert("RGB").resize((1024, 1024), Image.NEAREST)
        return np.asarray(image, dtype=np.uint8)[::-1].copy()


def _ice_map_source(ice_map):
    encoded = base64.b85encode(zlib.compress(ice_map.tobytes())).decode("ascii")
    encoded_lines = textwrap.wrap(encoded, width=100)
    literals = "\n".join(f"    {line!r}" for line in encoded_lines)
    height, width, channels = ice_map.shape
    return (
        f"_ICE_MAP_SHAPE = ({height}, {width}, {channels})\n"
        "_ICE_MAP_DATA = (\n"
        f"{literals}\n"
        ")\n"
        "if 'iceMap' not in globals():\n"
        "    iceMap = np.frombuffer(\n"
        "        zlib.decompress(base64.b85decode(_ICE_MAP_DATA)), dtype=np.uint8\n"
        "    ).reshape(_ICE_MAP_SHAPE)\n"
    )


def write_packages(terrain_source, function_sources, ice_map, structure_resources):
    build_structure_package(structure_resources, STRUCTURE_PACKAGE_PATH)

    source_parts = [
        "import base64\nimport zlib\nimport numpy as np\n",
        "TERRGEN_FORMAT = 'spectra3-terrgen-v2'\n",
        _ice_map_source(ice_map),
        *function_sources.values(),
        terrain_source,
    ]
    source = "\n\n".join(part.rstrip() for part in source_parts) + "\n"
    source = "\n".join(
        [line for line in source.splitlines() if "ChunkUpdated" not in line]
    )
    # here goes biomeOverride
    # source = nullify_branches(source, "biomeOverride")

    _validate_python(source, "terrgen.py")
    TERRAIN_SCRIPT_PATH.write_text(source, encoding="utf-8")

    SPECTRA3_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TERRAIN_SCRIPT_PATH, SPECTRA3_DIR / TERRAIN_SCRIPT_PATH.name)
    shutil.copy2(STRUCTURE_PACKAGE_PATH, SPECTRA3_DIR / STRUCTURE_PACKAGE_PATH.name)
    return source


def build_package(casproject_path=None):
    casproject_path = Path(casproject_path or ROOT / "casproject").resolve()
    initialize(casproject_path)

    terrain_source = extract_terrain()
    raw_structure_source, function_sources = extract_functions()
    structure_resources = collect_structure_resources(
        terrain_source, raw_structure_source, function_sources
    )
    ice_map = load_ice_map(casproject_path)

    return write_packages(
        terrain_source, function_sources, ice_map, structure_resources
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the spectra3 terrain script and structure package."
    )
    parser.add_argument(
        "--casproject",
        type=Path,
        default=ROOT / "casproject",
        help="Path to the decompiled CAS project containing Assets/",
    )
    import time

    st = time.time()
    build_package(parser.parse_args().casproject)
    print(f"took {time.time()-st}s")
