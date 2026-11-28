import mimetypes
import os
from flask import Flask, abort, render_template, request, send_from_directory

mimetypes.add_type("application/wasm", ".wasm")

app = Flask(__name__)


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


@app.route("/broken.tmp", methods=["POST"])
def save_broken_code():
    code = request.get_data(as_text=True)
    if not code:
        abort(400)
    with open(os.path.join(app.root_path, "broken.tmp"), "w", encoding="utf-8") as file:
        file.write(code)
    return "", 204


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
