import mimetypes
import os
import re
import sys
from flask import Flask, jsonify, render_template, request, send_from_directory

mimetypes.add_type("application/wasm", ".wasm")

static_py_dir = os.path.join(os.path.dirname(__file__), "static", "py")
sys.path.insert(0, static_py_dir)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@app.after_request
def add_security_headers(response):
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, "static"),
        "favicon.png",
        mimetype="image/png",
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/exec-sources", methods=["POST"])
def save_exec_sources():
    payload = request.get_json(silent=True)
    files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(files, dict) or not files:
        return jsonify(error="Expected a non-empty files object"), 400

    filename_pattern = re.compile(r"[A-Za-z][A-Za-z0-9_]*_[0-9]+\.py\Z")
    if any(
        not isinstance(filename, str)
        or not filename_pattern.fullmatch(filename)
        or not isinstance(source, str)
        for filename, source in files.items()
    ):
        return jsonify(error="Invalid source file entry"), 400

    output_dir = os.path.join(app.root_path, "tmp")
    os.makedirs(output_dir, exist_ok=True)
    for filename, source in files.items():
        with open(
            os.path.join(output_dir, filename), "w", encoding="utf-8"
        ) as source_file:
            source_file.write(source)

    return jsonify(saved=len(files))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
