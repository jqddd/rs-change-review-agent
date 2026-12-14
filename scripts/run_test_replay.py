"""Build and serve the local evidence viewer. Never invokes an LLM or algorithm."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import sys

from build_test_replay import DEFAULT_SUMMARY, VIEWER, export


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()
    result = export(args.summary)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(VIEWER)))
    except OSError as exc:
        print(f"Cannot bind port {args.port}: {exc}. Try --port {args.port + 1}", file=sys.stderr)
        return 1
    print(f"Replay ready: {result['cases']} cases, {result['tools']} tools", flush=True)
    print(f"Local: http://127.0.0.1:{args.port}", flush=True)
    print("Read-only evidence viewer. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
