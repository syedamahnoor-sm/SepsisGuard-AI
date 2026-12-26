"""Execute a notebook with the current Python's IPython kernel."""

import argparse
import json
from pathlib import Path
from time import monotonic

from jupyter_client import KernelManager


def execute(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    kernel = KernelManager(kernel_name="python3")
    kernel.start_kernel(cwd=str(path.parent))
    client = kernel.blocking_client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=45)
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            request = client.execute("".join(cell["source"]), allow_stdin=False)
            cell["outputs"] = []
            cell.get("metadata", {}).pop("execution", None)
            started = monotonic()
            while True:
                remaining = 240 - (monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Notebook cell exceeded 240 seconds")
                message = client.get_iopub_msg(timeout=remaining)
                if message["parent_header"].get("msg_id") != request:
                    continue
                kind = message["msg_type"]
                content = message["content"]
                if kind == "status" and content.get("execution_state") == "idle":
                    break
                if kind == "execute_input":
                    cell["execution_count"] = content["execution_count"]
                if kind == "error":
                    raise RuntimeError("\n".join(content["traceback"]))
                if kind == "stream":
                    cell["outputs"].append({"output_type": kind, **content})
                if kind in ("display_data", "execute_result"):
                    fields = ("data", "metadata")
                    if kind == "execute_result":
                        fields = (*fields, "execution_count")
                    cell["outputs"].append(
                        {"output_type": kind, **{name: content[name] for name in fields}}
                    )
            print(f"Cell {cell['execution_count']} finished", flush=True)
    finally:
        client.stop_channels()
        kernel.shutdown_kernel()
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    execute(parser.parse_args().notebook.resolve())
