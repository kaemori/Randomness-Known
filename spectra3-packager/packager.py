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


def _validate_python(source, name):
    try:
        ast.parse(source, filename=name)
    except SyntaxError as exc:
        raise ValueError(f"Invalid generated Python for {name}: {exc}") from exc


def build_package(casproject_path=None):
    casproject_path = Path(casproject_path or ROOT / "casproject").resolve()
    initialize(casproject_path)
    terrain_source = getfunc_as_py("WorldGeneration", "WorldGenerateTerrain")
    for old, new in (
        ("UpdateWorld()", ""),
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
    ):
        terrain_source = terrain_source.replace(old, new)
    raw_structure_source = getfunc_as_py(
        "WorldGeneration", "WorldGenerateStructures", as_func=True
    ).replace("OverrideSceneType.None", "None")
    structure_source = structure_shorthand(raw_structure_source)

    drop_capsule_source = getfunc_as_py(
        "WorldGeneration", "GenerateDropCapsules", as_func=True
    )
    drop_capsule_position = (
        "Vector2(xs_range_ambig(0 - int(halfWidth), halfWidth), "
        "xs_range_ambig(0 - int(halfWidth), halfWidth))"
    )
    corrected_drop_capsule_position = (
        "Vector2(xs_range_ambig(0 - int(halfWidth), halfWidth), "
        "xs_range_ambig(0 - int(halfHeight), halfHeight))"
    )
    if drop_capsule_source.count(drop_capsule_position) != 1:
        raise ValueError("Could not locate drop-capsule position generation")
    drop_capsule_source = drop_capsule_source.replace(
        drop_capsule_position, corrected_drop_capsule_position, 1
    )

    raw_sources = {
        "GenerateOres": getfunc_as_py(
            "WorldGeneration", "GenerateOres", as_func=True
        ).replace(
            "def GenerateOres(forceTitanium):",
            "def GenerateOres(forceTitanium=False):",
        ),
        "WorldGenerateStructures": structure_source,
        "GenerateTree": getfunc_as_py("WorldGeneration", "GenerateTree", as_func=True),
        "GenerateBigMushroom": getfunc_as_py(
            "WorldGeneration", "GenerateBigMushroom", as_func=True
        ),
        "GenerateDropCapsules": drop_capsule_source,
    }
    pod_sources = "\n".join(
        getfunc("WorldGeneration", function_name)
        for function_name in ("GenerateCollapsedPods", "GenerateLifePods")
    )
    resource_sources = [terrain_source, raw_structure_source]
    resource_sources.extend(
        source
        for name, source in raw_sources.items()
        if name != "WorldGenerateStructures"
    )
    resource_sources.append(pod_sources)
    structure_resources = get_resource_set("\n".join(resource_sources))
    print(structure_resources)
    structure_resources.update(
        {
            "magazinebase",
            "riflemagazine",
            "smallmagazine",
            "trader1",
            "trader2",
            "trader3",
        }
    )
    for function_name in (
        "WorldGenerateStructures",
        "GenerateDropCapsules",
    ):
        raw_sources[function_name] = structure_shorthand(raw_sources[function_name])
    function_layers = {
        name: {
            str(layer): collapse_biome_depth(
                source.replace("UpdateWorld()", "").replace("exit()", "return"),
                layer,
            )
            for layer in LAYERS
        }
        for name, source in raw_sources.items()
    }

    terrain_tree = ast.parse(terrain_source)
    if find_dispatch(terrain_tree, "biomeDepth") is None:
        terrain_layers = {str(layer): terrain_source for layer in LAYERS}
    else:
        terrain_layers = {
            str(layer): get_layer(terrain_source, layer) for layer in LAYERS
        }

    for layer, source in terrain_layers.items():
        _validate_python(
            "async def _run():\n" + textwrap.indent(source, "    "),
            f"WorldGenerateTerrain[{layer}]",
        )
    for function_name, layer_map in function_layers.items():
        for layer, source in layer_map.items():
            _validate_python(source, f"{function_name}[{layer}]")

    structure_package_path = OUTPUT_DIR / "structures.pkg"
    build_structure_package(structure_resources, structure_package_path)

    ice_map_path = casproject_path / "Assets" / "Texture2D" / "icemap.png"
    if not ice_map_path.is_file():
        raise FileNotFoundError(
            f"Required ice biome texture is missing: {ice_map_path}"
        )
    with Image.open(ice_map_path) as image:
        ice_map = np.asarray(image.convert("RGB"), dtype=np.uint8)[::-1].copy()

    packaged = {
        "format": "spectra3-terrgen-v1",
        "layers": list(LAYERS),
        "WorldGenerateTerrain": terrain_layers,
        "Functions": function_layers,
        "iceMap": ice_map,
    }
    terrain_package_path = OUTPUT_DIR / "terrgen.pkg"
    with terrain_package_path.open("wb") as package_file:
        pickle.dump(packaged, package_file, protocol=pickle.HIGHEST_PROTOCOL)

    SPECTRA3_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(terrain_package_path, SPECTRA3_DIR / terrain_package_path.name)
    shutil.copy2(structure_package_path, SPECTRA3_DIR / structure_package_path.name)
    return packaged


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
