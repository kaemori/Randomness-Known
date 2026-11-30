import ast
import json
import pickle
import numpy as np

from .generation import Environment
from .animation_curve import iceGenCurve, iceMinGenCurve
from .unity_random import splitmix64
from .state import WorldState
from .run_settings import DEFAULT_PRESET, RunSettings
from tools.liqfiller import place_liquids

_FUNCTIONS = (
    "GenerateOres",
    "WorldGenerateStructures",
    "GenerateTree",
    "GenerateBigMushroom",
    "GenerateDropCapsules",
)


def _remap(value, old_min, old_max, new_min, new_max):
    return new_min + (value - old_min) * (new_max - new_min) / (old_max - old_min)


class _NoiseMap(np.ndarray):
    def __new__(cls, values):
        return np.asarray(values).view(cls)

    def __getitem__(self, index):
        if (
            isinstance(index, tuple)
            and len(index) == 2
            and all(np.isscalar(value) for value in index)
            and any(not isinstance(value, (int, np.integer)) for value in index)
        ):
            x = float(np.clip(index[0], 0, self.shape[0] - 1))
            y = float(np.clip(index[1], 0, self.shape[1] - 1))
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            x1, y1 = min(x0 + 1, self.shape[0] - 1), min(y0 + 1, self.shape[1] - 1)
            wx, wy = x - x0, y - y0
            return (
                np.ndarray.__getitem__(self, (x0, y0)) * (1 - wx) * (1 - wy)
                + np.ndarray.__getitem__(self, (x1, y0)) * wx * (1 - wy)
                + np.ndarray.__getitem__(self, (x0, y1)) * (1 - wx) * wy
                + np.ndarray.__getitem__(self, (x1, y1)) * wx * wy
            )
        return np.ndarray.__getitem__(self, index)


def _wrap_noise(values):
    return _NoiseMap(values)


class _AwaitGenerationCalls(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Call(self, node):
        node = self.generic_visit(node)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "Remap":
            node = ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_remap", ctx=ast.Load()),
                    args=[func.value, *node.args],
                    keywords=node.keywords,
                ),
                node,
            )
            func = node.func
        is_noise_call = (
            isinstance(func, ast.Attribute)
            and func.attr == "noise"
            and isinstance(func.value, ast.Name)
            and func.value.id == "pyglslfnl"
        )
        should_await = (
            isinstance(func, ast.Name) and func.id in self.names
        ) or is_noise_call
        if not should_await:
            return node
        awaited = ast.Await(node)
        if is_noise_call:
            awaited = ast.Call(
                func=ast.Name(id="_wrap_noise", ctx=ast.Load()),
                args=[awaited],
                keywords=[],
            )
        return ast.copy_location(awaited, node)


def _async_functions(source, names):
    tree = ast.parse(source)
    transformed = _AwaitGenerationCalls(names).visit(tree)
    async_body = []
    for node in transformed.body:
        if isinstance(node, ast.FunctionDef):
            body = list(node.body)
            if not any(
                isinstance(statement, ast.Global) and "xs_state" in statement.names
                for statement in body
            ):
                body.insert(0, ast.Global(names=["xs_state"]))
            node = ast.AsyncFunctionDef(
                name=node.name,
                args=node.args,
                body=body,
                decorator_list=node.decorator_list,
                returns=node.returns,
                type_comment=node.type_comment,
            )
        async_body.append(node)
    transformed.body = async_body
    return ast.fix_missing_locations(transformed)


def _terrain_runner(source, names):
    tree = ast.parse(source.replace("exit()", "return"))
    tree = _AwaitGenerationCalls(names).visit(tree)
    runner = ast.AsyncFunctionDef(
        name="_run_terrain",
        args=ast.arguments(
            posonlyargs=[],
            args=[],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=[ast.Global(names=["xs_state"]), *tree.body],
        decorator_list=[],
    )
    module = ast.Module(body=[runner], type_ignores=[])
    return ast.fix_missing_locations(module)


def _resize_ice_map(image, width, height):
    source = np.asarray(image, dtype=np.float32) / 255.0
    source_height, source_width, _ = source.shape
    x = np.arange(width, dtype=np.float32) / width * (source_width - 1)
    y = np.arange(height, dtype=np.float32) / height * (source_height - 1)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, source_width - 1)
    y1 = np.minimum(y0 + 1, source_height - 1)
    x_weight = (x - x0)[None, :, None]
    y_weight = (y - y0)[:, None, None]
    top_left = source[y0[:, None], x0[None, :]]
    top_right = source[y0[:, None], x1[None, :]]
    bottom_left = source[y1[:, None], x0[None, :]]
    bottom_right = source[y1[:, None], x1[None, :]]
    return (
        top_left * (1.0 - x_weight) * (1.0 - y_weight)
        + top_right * x_weight * (1.0 - y_weight)
        + bottom_left * (1.0 - x_weight) * y_weight
        + bottom_right * x_weight * y_weight
    ).transpose(1, 0, 2)


def load_packages(terrain_path="terrgen.pkg", structures_path="structures.pkg"):
    with open(terrain_path, "rb") as package_file:
        terrain = pickle.load(package_file)
    with open(structures_path, "r", encoding="utf-8") as package_file:
        structures = json.load(package_file)
    if terrain.get("format") != "spectra3-terrgen-v1":
        raise ValueError("Unsupported terrain package format")
    if set(terrain.get("layers", ())) != set(range(11)):
        raise ValueError("Terrain package must include every layer from 0 to 10")
    for function_name in _FUNCTIONS:
        if function_name not in terrain.get("Functions", {}):
            raise ValueError(f"Terrain package is missing {function_name}")
        if set(terrain["Functions"][function_name]) != {
            str(layer) for layer in range(11)
        }:
            raise ValueError(f"Terrain package is missing layers for {function_name}")
    if set(terrain.get("WorldGenerateTerrain", {})) != {
        str(layer) for layer in range(11)
    }:
        raise ValueError("Terrain package must contain terrain code for layers 0 to 10")
    if structures.get("format") != "spectra3-structures-v1":
        raise ValueError("Unsupported structure package format")
    terrain["structures"] = structures["structures"]
    return terrain


async def generate_layer(
    package,
    layer,
    width=1024,
    height=1024,
    seed="purr",
    runsettings=DEFAULT_PRESET,
    is_merc_run=False,
    _consolelog=print,
):
    if layer not in package.get("layers", ()):
        raise ValueError(f"Terrain package does not contain layer {layer}")
    settings = RunSettings.from_preset_str(runsettings)
    world = WorldState.create(
        biome_depth=layer,
        width=width,
        height=height,
        chunk_width=16,
        chunk_height=16,
        run_settings=settings,
        random_state=splitmix64(seed),
        force_merc_run=is_merc_run,
        _consolelog=_consolelog,
    )
    env = Environment(world, package)
    scope = env.as_dict
    scope["iceMap"] = _resize_ice_map(package["iceMap"], width, height)
    scope["iceGenCurve"] = iceGenCurve
    scope["iceMinGenCurve"] = iceMinGenCurve
    scope["_wrap_noise"] = _wrap_noise
    scope["_remap"] = _remap
    settings_values = settings.settings
    env.totalLootRarity = settings_values["baselootdensity"] * (
        settings_values["lootmultiplier"] ** (layer + 1)
    )
    scope["totalLootRarity"] = env.totalLootRarity
    scope["totalTrapRarity"] = settings_values["basetrapdensity"] + (
        settings_values["trapincrease"] * layer
    )

    def bridge_random(function):
        def call(*args):
            explicit_state = (
                len(args) >= 1
                and isinstance(args[0], (list, tuple))
                and len(args[0]) == 4
            )
            if explicit_state:
                env.xs_state[:] = args[0]
                call_args = args[1:]
            else:
                call_args = args
            env.xs_state[:], value = function(env.xs_state, *call_args)
            scope["xs_state"] = tuple(env.xs_state)
            return (tuple(env.xs_state), value) if explicit_state else value

        return call

    from .unity_random import xs_range_ambig, xs_range_float, xs_range_int, xs_value

    scope.update(
        {
            "xs_value": bridge_random(xs_value),
            "xs_range_ambig": bridge_random(xs_range_ambig),
            "xs_range_float": bridge_random(xs_range_float),
            "xs_range_int": bridge_random(xs_range_int),
        }
    )

    def tracked_try_generate_specific(*args, **kwargs):
        result = env.try_generate_specific(*args, **kwargs)
        scope["xs_state"] = tuple(env.xs_state)
        return result

    scope["try_generate_specific"] = tracked_try_generate_specific
    generate_block_circle = env.GenerateBlockCircle

    def tracked_generate_block_circle(*args, **kwargs):
        result = generate_block_circle(*args, **kwargs)
        scope["xs_state"] = tuple(env.xs_state)
        return result

    scope["GenerateBlockCircle"] = tracked_generate_block_circle
    generate_object_at_pos = env.GenerateObjectAtPos

    def tracked_generate_object_at_pos(*args, **kwargs):
        result = generate_object_at_pos(*args, **kwargs)
        scope["xs_state"] = tuple(env.xs_state)
        return result

    scope["GenerateObjectAtPos"] = tracked_generate_object_at_pos
    place_liquids_call = env.PlaceLiquids

    def tracked_place_liquids(*args, **kwargs):
        result = place_liquids_call(*args, **kwargs)
        scope["xs_state"] = tuple(env.xs_state)
        return result

    scope["PlaceLiquids"] = tracked_place_liquids

    generate_world_borders = env.WorldGenerateWorldBorders

    def tracked_generate_world_borders():
        result = generate_world_borders()
        scope["xs_state"] = tuple(env.xs_state)
        return result

    scope["WorldGenerateWorldBorders"] = tracked_generate_world_borders
    place_chip = env.WorldPlaceChip

    def tracked_place_chip():
        result = place_chip()
        scope["xs_state"] = tuple(env.xs_state)
        return result

    scope["WorldPlaceChip"] = tracked_place_chip

    sources = {name: package["Functions"][name][str(layer)] for name in _FUNCTIONS}
    compiled_functions = {}
    exec_sources = {}
    for name in _FUNCTIONS:
        source = sources[name].replace("exit()", "return")
        tree = _async_functions(source, set(_FUNCTIONS))
        filename = f"{name}_{layer}.py"
        compiled_functions[name] = compile(tree, f"<{name}:{layer}>", "exec")
        exec_sources[filename] = ast.unparse(tree)

    terrain_source = package["WorldGenerateTerrain"][str(layer)]
    runner_tree = _terrain_runner(terrain_source, set(_FUNCTIONS))
    compiled_terrain = compile(runner_tree, f"<WorldGenerateTerrain:{layer}>", "exec")
    exec_sources[f"WorldGenerateTerrain_{layer}.py"] = ast.unparse(runner_tree)
    from js import window

    await window.saveExecSources(json.dumps({"files": exec_sources}))
    for name in _FUNCTIONS:
        exec(compiled_functions[name], scope)
    exec(compiled_terrain, scope)
    await scope["_run_terrain"]()
    scope["WorldGenerateWorldBorders"]()
    scope["WorldPlaceChip"]()
    return world


def world_summary(world):
    blocks = world.world_blocks
    solid = int(((blocks > 0) & (blocks <= 42)).sum())
    liquid = int((blocks >= 43).sum())
    return {
        "width": world.width,
        "height": world.height,
        "layer": world.biome_depth,
        "solidTiles": solid,
        "liquidTiles": liquid,
        "entities": len(world.world_entities),
    }
