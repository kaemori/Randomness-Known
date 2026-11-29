import asyncio
import json

from js import HTMLButtonElement, document
from pyodide.ffi import create_proxy
from pyodide.ffi.wrappers import add_event_listener

from csharpshims.runtime import (
    generate_layer,
    load_packages,
    world_summary,
)
from csharpshims.run_settings import RunSettings, DEFAULT_PRESET
from terrain_renderer import TerrainRenderer

renderer = TerrainRenderer(window_size=(1200, 800))
runsettings_preview = document.getElementById("runsettings-preview")


async def handle_generate_start(_event):
    button: HTMLButtonElement = document.getElementById("run-btn")
    output = document.getElementById("output")
    layer = int(document.getElementById("layer-select").value)
    seed = document.getElementById("seed").value
    runsettings = document.getElementById("runsettings").value
    if runsettings == "":
        runsettings = DEFAULT_PRESET

    button.disabled = True
    output.innerText = f"Generating layer {layer+1}..."
    try:
        package = load_packages()
        world = await generate_layer(package, layer, seed=seed, runsettings=runsettings)
        renderer.set_world(world)
        output.innerText = json.dumps(world_summary(world), indent=2)
    except Exception as error:
        output.innerText = f"Generation failed: {error}"
        raise
    finally:
        button.disabled = False


async def handle_runsettings_update(_event):
    val = _event.target.value
    if val == "":
        val = DEFAULT_PRESET

    try:
        parsed = RunSettings.from_preset_str(val).settings
        runsettings_preview.innerText = json.dumps(parsed, indent=2)
    except:
        runsettings_preview.innerText = "bad preset!"


def setup():
    button: HTMLButtonElement = document.getElementById("run-btn")
    button.innerText = "Generate world"
    button.disabled = False
    button.addEventListener("click", create_proxy(handle_generate_start))

    runsettings_input = document.getElementById("runsettings")
    add_event_listener(runsettings_input, "input", handle_runsettings_update)


setup()
asyncio.ensure_future(renderer.run())
