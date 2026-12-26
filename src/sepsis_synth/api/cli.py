"""CLI commands for the Phase 7 backend (imported lazily by ``sepsis_synth.cli``).

api-bootstrap   Generate demo models (with provenance), cohorts, reports and storage.
serve           Run the API with uvicorn on a loopback address (default 127.0.0.1:8000).
export-openapi  Write the OpenAPI document to a JSON file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def cmd_api_bootstrap(args: argparse.Namespace) -> int:
    from sepsis_synth.api.bootstrap import bootstrap

    bootstrap(
        args.data_dir, reports=args.reports, force=args.force,
        without_xgboost=args.without_xgboost,
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from sepsis_synth.api.app import create_app
    from sepsis_synth.api.config import Settings

    overrides = {"host": args.host, "port": args.port}
    if args.data_dir:
        overrides["data_dir"] = Path(args.data_dir)
    settings = Settings.from_env(**overrides)  # validates the loopback-only host
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        access_log=False,
        server_header=False,
        proxy_headers=False,
    )
    return 0


def cmd_export_openapi(args: argparse.Namespace) -> int:
    from sepsis_synth.api.app import create_app
    from sepsis_synth.api.config import Settings

    settings = Settings.from_env(**({"data_dir": Path(args.data_dir)} if args.data_dir else {}))
    doc = create_app(settings).openapi()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out} ({len(doc['paths'])} paths)")
    return 0


def add_api_parsers(sub) -> None:
    p = sub.add_parser("api-bootstrap", help="create demo data for the API backend")
    p.add_argument("--data-dir", default="outputs/app")
    p.add_argument(
        "--reports",
        choices=("fast", "none"),
        default="fast",
        help="also generate small Phase 3-6 reports (default) or skip them",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="regenerate: removes the bootstrap's own sub-directories first",
    )
    p.add_argument(
        "--without-xgboost", action="store_true",
        help="build the offline demo with the other models; requires --reports none",
    )
    p.set_defaults(func=cmd_api_bootstrap)

    p = sub.add_parser("serve", help="run the local API server (loopback only)")
    p.add_argument("--data-dir", default=None, help="default: SEPSIS_API_DATA_DIR or outputs/app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("export-openapi", help="write the OpenAPI JSON document")
    p.add_argument("--output", "-o", default="docs/openapi.json")
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=cmd_export_openapi)
