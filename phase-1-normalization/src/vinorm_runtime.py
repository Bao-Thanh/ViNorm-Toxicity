"""Select the project's Python before importing any ML libraries."""
import os
from pathlib import Path
import subprocess
import sys


def use_project_python():
    # Configure both the direct interpreter and any relaunched child before
    # NumPy/SciPy can initialize their native worker pools.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_DEFAULT_NUM_THREADS"] = "1"
    if os.name == "nt":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    phase = Path(__file__).resolve().parents[1]
    env = phase / ".venv"
    executable = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.is_file() or Path(sys.prefix).resolve() == env.resolve():
        return
    if os.environ.get("_VINORM_LAUNCHED") == str(env):
        raise SystemExit("Cannot activate phase-1-normalization/.venv. Check pyvenv.cfg.")
    child_env = os.environ.copy()
    child_env.pop("PYTHONHOME", None)
    child_env.update(_VINORM_LAUNCHED=str(env), VIRTUAL_ENV=str(env),
                     PATH=str(executable.parent) + os.pathsep + child_env.get("PATH", ""))
    print("ViNorm: using phase-1-normalization/.venv", flush=True)
    # Keep the parent alive for Windows Code Runner and forward its console streams.
    command = [str(executable), "-u", *sys.argv]
    raise SystemExit(subprocess.call(command, env=child_env))
