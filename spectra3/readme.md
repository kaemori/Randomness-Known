After the two package assets have been generated, run the app from this directory with `python app.py`, then open `http://127.0.0.1:5000` in a browser with WebGPU support. Select any layer from 0 to 10 and click **Generate world**; the page reports generated solid tiles, liquid tiles, and entities without drawing a canvas.

The Flask app only serves the page and static assets. Terrain generation, pod placement, GPU noise, liquid filling, and world assembly all run in the browser.

The browser loads the generated terrain script and a read-only prefab-data asset:

- `static/py/terrgen.py` contains the terrain, ore, structure, tree, mushroom, drop-capsule, and entity-placement generators as Python functions, plus a default ice-biome map. Layer selection is handled at runtime by the client shims and world state.
- `static/py/structures.pkg` contains sparse prefab tilemaps and entity transforms extracted from the decompiled Unity project, serialized as versioned JSON.

The generation shims also implement collapsed and intact lifepod placement from packaged prefabs. They run the packaged `WorldPlaceEntities` coroutine after player placement. `DistributeEntities` samples seeded spawn positions and checks solid terrain through `OverlapPoint` and raycasts; axis-aligned rays use grid stepping, while non-axis-aligned rays use 2D Amanatides–Woo traversal. Entity transforms are serialized directly. Component metadata is omitted; only crystal entities at biome depth 7 retain NBT data.

To build or refresh these assets, run `python packager.py --casproject <path-to-casproject>` from `spectra3-packager` (the option defaults to `spectra3-packager/casproject`). The packager writes the terrain script and prefab-data asset there and copies them into spectra3's static directory. The CAS assets are intentionally not checked in; generated assets are intended to be committed as read-only browser inputs. The terrain script's `async` iterator functions yield through `_yield_control`, supplied by the client runtime. Generation requires a browser with WebGPU; terrain noise calls are awaited through the GPU FNL shim.

The `gpu_fnl` module in `static/py/gpu_fnl.py` runs the WGSL compute shader through the browser's WebGPU API. Since GPU dispatch is asynchronous in the browser, call it with `await`:

```python
from gpu_fnl import PERLIN, FBM, noise

field = await noise(1024, 1024, seed=123, type=PERLIN, fractal=FBM, octaves=5)
```

`field` is a NumPy array with shape `(width, height)`. `freq` can be a scalar or a NumPy frequency map with the same shape. The module exports `OPENSIMPLEX2`, `PERLIN`, `VALUE`, `CELLULAR`, `OPENSIMPLEX2S`, `NONE`, `FBM`, `RIDGED`, and `PINGPONG`.

The serialized world model has one integer `worldblocks` grid: `0` is air, `1`-`42` are solid tile IDs, and `43+` are liquid tile IDs. `worldentities` is a separate list of records with an `assetpath` and a transform containing a two-dimensional position, degree rotation, `isFlipped`, and scale. The optional `nbt` object is emitted only for crystal entities at biome depth 7 and contains crystal color, light intensity, effects, and scale.
