"""ViNorm local demo. Run this file from VS Code with no arguments."""
import argparse
from pathlib import Path
import sys
import webbrowser

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase-1-normalization" / "src"))
sys.path.insert(0, str(ROOT / "phase-2-toxic-detection" / "src"))


def main():
    from vinorm_runtime import use_project_python
    use_project_python()
    from backend.server import serve
    from backend.engine import Engine
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    cli.add_argument("--no-browser", action="store_true")
    options = cli.parse_args()
    engine = Engine(options.device)
    try:
        server = serve(engine, options.port)
    except OSError as exc:
        if options.port != 8765 or exc.errno not in (48, 98, 10048):
            raise
        server = serve(engine, 0)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"ViNorm: {url}   (Ctrl+C to stop)", flush=True)
        if not options.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
