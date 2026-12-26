"""Run Playwright on Windows with explicitly managed native child processes."""

import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def wait_for(url: str, process: subprocess.Popen) -> None:
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError(f"Server process exited ({process.returncode}): {url}")
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        sleep(0.3)
    raise RuntimeError(f"Server startup timed out: {url}")


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=15)


def main() -> int:
    env = {
        **os.environ,
        "SG_E2E_EXTERNAL": "1",
        "SG_E2E_SOURCE": os.environ.get("SG_E2E_SOURCE", "outputs/final-demo"),
        "SG_E2E_API_PORT": os.environ.get("SG_E2E_API_PORT", "8775"),
        "SG_E2E_WEB_PORT": os.environ.get("SG_E2E_WEB_PORT", "5184"),
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
    }
    api = f"http://127.0.0.1:{env['SG_E2E_API_PORT']}"
    web = f"http://127.0.0.1:{env['SG_E2E_WEB_PORT']}"
    env["SG_API_TARGET"] = api
    logs = ROOT / "artifacts"
    logs.mkdir(exist_ok=True)
    with ExitStack() as stack:
        api_log = stack.enter_context((logs / "playwright-backend.log").open("w"))
        backend = subprocess.Popen(
            [sys.executable, "e2e/start_backend.py"],
            cwd=FRONTEND,
            env=env,
            stdout=api_log,
            stderr=subprocess.STDOUT,
        )
        stack.callback(stop, backend)
        wait_for(f"{api}/api/v1/health", backend)
        web_log = stack.enter_context((logs / "playwright-frontend.log").open("w"))
        vite = subprocess.Popen(
            [
                "node",
                "node_modules/vite/bin/vite.js",
                "preview",
                "--port",
                env["SG_E2E_WEB_PORT"],
                "--strictPort",
                "--mode",
                "e2e",
            ],
            cwd=FRONTEND,
            env=env,
            stdout=web_log,
            stderr=subprocess.STDOUT,
        )
        stack.callback(stop, vite)
        wait_for(f"{web}/", vite)
        return subprocess.call(
            ["node", "node_modules/@playwright/test/cli.js", "test", *sys.argv[1:]],
            cwd=FRONTEND,
            env=env,
        )


if __name__ == "__main__":
    raise SystemExit(main())
