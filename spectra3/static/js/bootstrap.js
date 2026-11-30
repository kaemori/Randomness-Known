const generation_console = document.getElementById("generation-console");
function consolelog(text) {
  generation_console.value += text + "\n";
  generation_console.scrollTop = generation_console.scrollHeight;
}

async function initPyodideApp() {
  const loaderTag = document.getElementById("py-loader");
  const indexURL = loaderTag.dataset.indexUrl;
  const entryScript = loaderTag.dataset.entryScript;
  const pkgUrl = loaderTag.dataset.pkgUrl;

  const toolsFiles = ["asset_manifest.py", "liqfiller.py"];
  const shimFiles = [
    "__init__.py",
    "animation_curve.py",
    "fast_noise_lite.py",
    "generation.py",
    "run_settings.py",
    "runtime.py",
    "state.py",
    "unity.py",
    "unity_random.py",
    "vectors.py",
  ];

  generation_console.value = "";
  consolelog("Loading files...");
  const [
    pyodide,
    terrRendRes,
    pkgRes,
    structuresRes,
    assetsManifestRes,
    mainRes,
    gpuFnlRes,
    toolsResponses,
    shimResponses,
  ] = await Promise.all([
    loadPyodide({ indexURL }),
    fetch("/static/py/terrain_renderer.py"),
    fetch(pkgUrl),
    fetch("/static/py/structures.pkg"),
    fetch("/static/terrain-assets/manifest.json"),
    fetch(entryScript),
    fetch("/static/py/gpu_fnl.py"),
    Promise.all(toolsFiles.map((file) => fetch(`/static/py/tools/${file}`))),
    Promise.all(
      shimFiles.map((file) => fetch(`/static/py/csharpshims/${file}`)),
    ),
  ]);

  for (const [name, response] of [
    ["terrain renderer", terrRendRes],
    ["terrain package", pkgRes],
    ["structure package", structuresRes],
    ["terrain asset manifest", assetsManifestRes],
    ["Python entry script", mainRes],
    ["GPU noise shim", gpuFnlRes],
    ...toolsResponses.map((response, i) => [`tool ${toolsFiles[i]}`, response]),
    ...shimResponses.map((response, i) => [`shim ${shimFiles[i]}`, response]),
  ]) {
    if (!response.ok) {
      throw new Error(`Could not load ${name}: HTTP ${response.status}`);
    }
  }

  const pkgBytes = new Uint8Array(await pkgRes.arrayBuffer());
  pyodide.FS.writeFile("/home/pyodide/terrgen.pkg", pkgBytes);
  const structBytes = new Uint8Array(await structuresRes.arrayBuffer());
  pyodide.FS.writeFile("/home/pyodide/structures.pkg", structBytes);

  const assetManifest = await assetsManifestRes.json();
  const assetFiles = [
    ...assetManifest.blocks.map((name) => ({
      url: `/static/terrain-assets/blocks/${name}.png`,
      path: `/home/pyodide/terrain-assets/blocks/${name}.png`,
    })),
    ...assetManifest.entities.map((name) => ({
      url: `/static/terrain-assets/entities/${name}.png`,
      path: `/home/pyodide/terrain-assets/entities/${name}.png`,
    })),
    ...assetManifest.liquids.map((name) => ({
      url: `/static/terrain-assets/liquids/${name}.png`,
      path: `/home/pyodide/terrain-assets/liquids/${name}.png`,
    })),
  ];
  const assetResponses = await Promise.all(
    assetFiles.map(({ url }) => fetch(url)),
  );
  for (const [index, response] of assetResponses.entries()) {
    if (!response.ok) {
      throw new Error(`Could not load terrain asset: HTTP ${response.status}`);
    }
    assetFiles[index].bytes = new Uint8Array(await response.arrayBuffer());
  }
  pyodide.FS.mkdirTree("/home/pyodide/terrain-assets/blocks");
  pyodide.FS.mkdirTree("/home/pyodide/terrain-assets/entities");
  pyodide.FS.mkdirTree("/home/pyodide/terrain-assets/liquids");
  pyodide.FS.writeFile(
    "/home/pyodide/terrain-assets/manifest.json",
    JSON.stringify(assetManifest),
  );
  for (const asset of assetFiles) {
    pyodide.FS.writeFile(asset.path, asset.bytes);
  }

  pyodide.FS.writeFile("/home/pyodide/gpu_fnl.py", await gpuFnlRes.text());
  pyodide.FS.writeFile(
    "/home/pyodide/terrain_renderer.py",
    await terrRendRes.text(),
  );

  pyodide.FS.mkdirTree("/home/pyodide/tools");
  for (let i = 0; i < toolsFiles.length; i++) {
    const fileCode = await toolsResponses[i].text();
    pyodide.FS.writeFile(`/home/pyodide/tools/${toolsFiles[i]}`, fileCode);
  }

  pyodide.FS.mkdirTree("/home/pyodide/csharpshims");
  for (let i = 0; i < shimFiles.length; i++) {
    pyodide.FS.writeFile(
      `/home/pyodide/csharpshims/${shimFiles[i]}`,
      await shimResponses[i].text(),
    );
  }

  consolelog("Loading modules...");
  await pyodide.loadPackage("numpy");
  await pyodide.loadPackage("scipy");
  await pyodide.loadPackage("pygame-ce");

  const terrain_canvas = document.getElementById("canvas");
  terrain_canvas.tabIndex = 0;
  terrain_canvas.style.touchAction = "none";
  terrain_canvas.addEventListener("pointerdown", () => terrain_canvas.focus());
  const editableSelector = "input, textarea, select, [contenteditable='true']";
  document.querySelectorAll(editableSelector).forEach((control) => {
    control.addEventListener("focus", () => terrain_canvas.blur());
  });
  terrain_canvas.addEventListener("wheel", (event) => event.preventDefault(), {
    passive: false,
  });
  pyodide.canvas.setCanvas2D(terrain_canvas);

  window.saveExecSources = async (payload) => {
    const response = await fetch("/api/exec-sources", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload,
    });
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(
        result.error ||
          `Could not save executed source: HTTP ${response.status}`,
      );
    }
  };

  consolelog("Initializing canvas...");
  await pyodide.runPythonAsync(await mainRes.text());
}

initPyodideApp().catch((error) => {
  if (generation_console) {
    consolelog(`Initialization failed: ${error.message}`);
  }
  console.error(error);
});
