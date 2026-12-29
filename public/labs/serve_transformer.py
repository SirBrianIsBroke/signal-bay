"""Serve trained Signal Bay weights from a loopback-only HTTP endpoint."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter

import tensorflow as tf

from mini_transformer import CONTEXT_LENGTH, Decoder, TOKEN_ID, encode, generate


def handler_for(model):
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def write_json(self, status, data):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/generate":
                return self.write_json(404, {"error": "Use POST /generate."})

            host = self.headers.get("Host")
            port = self.server.server_port
            if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return self.write_json(403, {"error": "Use the local server address."})
            origin = self.headers.get("Origin")
            site = self.headers.get("Sec-Fetch-Site")
            if (origin is not None and origin != f"http://{host}") or site in {"cross-site", "same-site"}:
                return self.write_json(403, {"error": "Use a same-origin request."})
            if self.headers.get_content_type() != "application/json":
                return self.write_json(415, {"error": "Use application/json."})
            lengths = self.headers.get_all("Content-Length", [])
            if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdigit():
                return self.write_json(400, {"error": "Send a single Content-Length."})

            try:
                length = int(lengths[0])
                if not 1 <= length <= 2048:
                    return self.write_json(400, {"error": "Send a JSON body of at most 2048 bytes."})
                body = self.rfile.read(length)
                if len(body) != length:
                    return self.write_json(400, {"error": "Incomplete JSON body."})
                data = json.loads(body)
            except (ValueError, RecursionError):
                return self.write_json(400, {"error": "Expected a JSON object."})

            prompt = data.get("prompt") if isinstance(data, dict) else None
            if not isinstance(prompt, str):
                return self.write_json(400, {"error": "prompt must be a string."})
            try:
                ids = encode(prompt)
            except KeyError as error:
                return self.write_json(400, {"error": f"Unknown token: {error.args[0]}"})
            if not 1 <= len(ids) <= CONTEXT_LENGTH:
                return self.write_json(400, {"error": f"Use 1–{CONTEXT_LENGTH} prompt tokens."})

            started = perf_counter()
            continuation = generate(model, prompt, count=3)
            elapsed_ms = (perf_counter() - started) * 1000
            return self.write_json(200, {"continuation": continuation, "generation_ms": round(elapsed_ms, 2)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    model = Decoder()
    model(tf.constant([[TOKEN_ID["<start>"]]]))
    model.load_weights(args.weights)

    with HTTPServer(("127.0.0.1", args.port), handler_for(model)) as server:
        print(f"Listening on http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
