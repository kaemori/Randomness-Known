import json
import os
import numpy

from js import HTMLButtonElement, document
from pyodide.ffi import create_proxy
from pyodide.http import pyfetch

from csharpshims.runtime import generate_layer, load_packages, world_summary


async def handle_click(_event):
    button: HTMLButtonElement = document.getElementById("run-btn")
    output = document.getElementById("output")
    layer = int(document.getElementById("layer-select").value)
    seed = document.getElementById("seed").value
    button.disabled = True
    output.innerText = f"Generating layer {layer}..."
    try:
        os.remove("/home/pyodide/broken.tmp")
    except FileNotFoundError:
        pass
    try:
        package = load_packages()
        world = await generate_layer(package, layer, seed=seed)
        output.innerText = json.dumps(world_summary(world), indent=2)
    except Exception as error:
        output.innerText = f"Generation failed: {error}"
        try:
            with open("/home/pyodide/broken.tmp", "r", encoding="utf-8") as file:
                attempted_code = file.read()
        except FileNotFoundError:
            attempted_code = None
        if attempted_code is not None:
            try:
                response = await pyfetch(
                    "/broken.tmp", method="POST", body=attempted_code
                )
                if response.status >= 400:
                    output.innerText += (
                        f"\nCould not save broken.tmp: HTTP {response.status}"
                    )
            except Exception as save_error:
                output.innerText += f"\nCould not save broken.tmp: {save_error}"
        raise
    finally:
        button.disabled = False


def setup():
    button: HTMLButtonElement = document.getElementById("run-btn")
    button.innerText = "Generate world"
    button.disabled = False
    button.addEventListener("click", create_proxy(handle_click))


setup()
