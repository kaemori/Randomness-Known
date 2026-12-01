import argparse
import ast
import pickle
import shutil
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image

from cparser.csfunc import getfunc, getfunc_as_py
from cparser.splitter import (
    collapse_biome_depth,
    find_dispatch,
    get_layer,
)
from cparser.structure_shorthand import structure_shorthand
from structures import build_structure_package, get_resource_set, initialize

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT
SPECTRA3_DIR = ROOT.parent / "spectra3" / "static" / "py"
LAYERS = tuple(range(11))

TERRAIN_PACKAGE_PATH = OUTPUT_DIR / "terrgen.pkg"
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
    ),
    "WorldGenerateStructures": (("OverrideSceneType.None", "None"),),
    "GenerateOres": (
        ("def GenerateOres(forceTitanium):", "def GenerateOres(forceTitanium=False):"),
    ),
}

SIMPLE_FUNCTIONS = (
    "GenerateOres",
    "GenerateTree",
    "GenerateBigMushroom",
    "GenerateDropCapsules",
)

NEEDS_STRUCTURE_SHORTHAND = ("WorldGenerateStructures", "GenerateDropCapsules")
POD_FUNCTIONS = ("GenerateCollapsedPods", "GenerateLifePods")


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


def _split_by_layer(source):
    return {
        str(layer): collapse_biome_depth(source.replace("exit()", "return"), layer)
        for layer in LAYERS
    }


def _split_terrain_by_layer(terrain_source):
    return {str(layer): get_layer(terrain_source, layer) for layer in LAYERS}


def extract_terrain():
    terrain_source = _extract_function("WorldGenerateTerrain", as_func=False)
    terrain_layers = _split_terrain_by_layer(terrain_source)
    for layer, source in terrain_layers.items():
        _validate_python(
            "async def _run():\n" + textwrap.indent(source, "    "),
            f"WorldGenerateTerrain[{layer}]",
        )
    return terrain_source, terrain_layers


def extract_functions():
    raw_sources = {name: _extract_function(name) for name in SIMPLE_FUNCTIONS}
    raw_structure_source = _extract_function("WorldGenerateStructures")
    raw_sources["WorldGenerateStructures"] = structure_shorthand(raw_structure_source)

    layered_sources = {}
    for name, source in raw_sources.items():
        if name in NEEDS_STRUCTURE_SHORTHAND and name != "WorldGenerateStructures":
            source = structure_shorthand(source)
            raw_sources[name] = source
        layered_sources[name] = _split_by_layer(source)
        for layer, layer_source in layered_sources[name].items():
            _validate_python(layer_source, f"{name}[{layer}]")

    return raw_structure_source, raw_sources, layered_sources


def collect_structure_resources(terrain_source, raw_structure_source, raw_sources):
    pod_source = "\n".join(getfunc("WorldGeneration", name) for name in POD_FUNCTIONS)
    scanned_sources = [terrain_source, raw_structure_source]
    scanned_sources += [
        src for name, src in raw_sources.items() if name != "WorldGenerateStructures"
    ]
    scanned_sources.append(pod_source)
    return get_resource_set("\n".join(scanned_sources))


def load_ice_map(casproject_path):
    ice_map_path = casproject_path / "Assets" / "Texture2D" / "icemap.png"
    if not ice_map_path.is_file():
        raise FileNotFoundError(
            f"Required ice biome texture is missing: {ice_map_path}"
        )
    with Image.open(ice_map_path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)[::-1].copy()


def write_packages(terrain_layers, function_layers, ice_map, structure_resources):
    build_structure_package(structure_resources, STRUCTURE_PACKAGE_PATH)

    packaged = {
        "format": "spectra3-terrgen-v1",
        "layers": list(LAYERS),
        "WorldGenerateTerrain": terrain_layers,
        "Functions": function_layers,
        "iceMap": ice_map,
    }
    with TERRAIN_PACKAGE_PATH.open("wb") as package_file:
        pickle.dump(packaged, package_file, protocol=pickle.HIGHEST_PROTOCOL)

    SPECTRA3_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TERRAIN_PACKAGE_PATH, SPECTRA3_DIR / TERRAIN_PACKAGE_PATH.name)
    shutil.copy2(STRUCTURE_PACKAGE_PATH, SPECTRA3_DIR / STRUCTURE_PACKAGE_PATH.name)
    return packaged


def build_package(casproject_path=None):
    casproject_path = Path(casproject_path or ROOT / "casproject").resolve()
    initialize(casproject_path)

    terrain_source, terrain_layers = extract_terrain()
    raw_structure_source, raw_sources, function_layers = extract_functions()
    structure_resources = collect_structure_resources(
        terrain_source, raw_structure_source, raw_sources
    )
    ice_map = load_ice_map(casproject_path)

    return write_packages(terrain_layers, function_layers, ice_map, structure_resources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the spectra3 terrain and structure packages."
    )
    parser.add_argument(
        "--casproject",
        type=Path,
        default=ROOT / "casproject",
        help="Path to the decompiled CAS project containing Assets/",
    )
    build_package(parser.parse_args().casproject)
