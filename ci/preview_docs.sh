#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

PORT="${PORT:-8080}"

if [[ ! -d "$REPO_ROOT/docs/_build/html" ]]; then
    echo "No build found — running initial build..."
    bash "$SCRIPT_DIR/build_docs.sh"
fi

uv run --group docs python - "$PORT" "$REPO_ROOT/docs/_build/html" <<'PY'
import errno
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import sys

port = int(sys.argv[1])
handler = partial(SimpleHTTPRequestHandler, directory=sys.argv[2])
try:
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
except OSError as error:
    if error.errno != errno.EADDRINUSE:
        raise
    alternative_port = 8081 if port != 8081 else 8082
    print(
        f"Port {port} is already in use. Stop the existing server with Ctrl+C "
        "in its terminal, or choose another port:\n"
        f"  PORT={alternative_port} ci/preview_docs.sh",
        file=sys.stderr,
    )
    sys.exit(1)

with server:
    print(f"Serving docs at http://localhost:{port}/ — press Ctrl+C to stop", flush=True)
    print("Run ./ci/build_docs.sh in another terminal to rebuild", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
PY
