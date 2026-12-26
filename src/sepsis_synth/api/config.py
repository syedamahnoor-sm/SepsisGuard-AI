"""Application settings from environment variables (prefix ``SEPSIS_API_``).

Every limit that bounds work or memory lives here so tests and deployments can tighten
them. Paths are resolved once at start-up; API requests can never supply a path.
"""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

ENV_PREFIX = "SEPSIS_API_"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_CORS = ("http://localhost:5173", "http://127.0.0.1:5173")
DEFAULT_ALLOWED_HOSTS = ("127.0.0.1", "localhost", "::1")


def is_loopback(host: str) -> bool:
    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    """Backend configuration. ``Settings.from_env()`` reads ``SEPSIS_API_*`` variables."""

    data_dir: Path = Path("outputs/app")
    #: Additional trusted directories whose sub-directories hold Phase 3-6 report JSON
    #: files (e.g. ``outputs``). Read-only; JSON only.
    extra_report_dirs: tuple[Path, ...] = ()
    physionet_report_dir: Path = Path("reports")
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = DEFAULT_CORS
    #: Accepted ``Host`` header names (port ignored). Rejecting other names blocks DNS
    #: rebinding: a hostile site resolving its own name to 127.0.0.1 is refused.
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS
    log_level: str = "INFO"
    # Request and computation limits.
    max_request_bytes: int = 1_000_000
    max_history_rows: int = 500
    max_batch_patients: int = 50
    max_batch_rows: int = 5_000
    max_page_size: int = 200
    max_cohort_patients: int = 200
    max_cohort_hours: int = 96
    max_cohorts_cached: int = 4
    max_sessions: int = 50
    max_session_patients: int = 20
    max_steps_per_request: int = 24
    max_text_chars: int = 2_000
    # Explanations and jobs.
    global_explain_rows: int = 200
    global_explain_rows_agnostic: int = 20
    agnostic_background_rows: int = 50
    job_workers: int = 1
    job_queue_size: int = 8
    job_timeout_seconds: float = 300.0
    job_ttl_seconds: float = 3_600.0
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        object.__setattr__(
            self, "extra_report_dirs", tuple(Path(p) for p in self.extra_report_dirs)
        )
        object.__setattr__(self, "cors_origins", tuple(self.cors_origins))
        if not is_loopback(self.host):
            raise ValueError(
                f"host {self.host!r} is not a loopback address; this educational backend "
                "only binds to localhost"
            )
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be in 1..65535")
        for origin in self.cors_origins:
            if origin == "*" or not origin.startswith(("http://", "https://")):
                raise ValueError(f"CORS origin {origin!r} must be an explicit http(s) origin")
        object.__setattr__(self, "allowed_hosts", tuple(h.lower() for h in self.allowed_hosts))
        if not self.allowed_hosts or any("*" in h for h in self.allowed_hosts):
            raise ValueError("allowed_hosts must list explicit host names")
        positive = [f.name for f in fields(self) if f.name.startswith(("max_", "job_"))]
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    # Derived locations (fixed, never request-controlled).
    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def text_models_dir(self) -> Path:
        return self.data_dir / "text_models"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None, **overrides) -> Settings:
        env = os.environ if environ is None else environ
        values: dict = {}
        for f in fields(cls):
            key = ENV_PREFIX + f.name.upper()
            if key not in env or f.name == "extra":
                continue
            raw = env[key]
            if f.name in ("data_dir", "physionet_report_dir"):
                values[f.name] = Path(raw)
            elif f.name == "extra_report_dirs":
                values[f.name] = tuple(Path(p.strip()) for p in raw.split(",") if p.strip())
            elif f.name in ("cors_origins", "allowed_hosts"):
                values[f.name] = tuple(o.strip() for o in raw.split(",") if o.strip())
            elif f.type in ("int",):
                values[f.name] = int(raw)
            elif f.type in ("float",):
                values[f.name] = float(raw)
            else:
                values[f.name] = raw
        settings = cls(**values)
        return replace(settings, **overrides) if overrides else settings

    def resolved(self) -> Settings:
        return replace(
            self,
            data_dir=self.data_dir.expanduser().resolve(),
            physionet_report_dir=self.physionet_report_dir.expanduser().resolve(),
            extra_report_dirs=tuple(p.expanduser().resolve() for p in self.extra_report_dirs),
        )

    @property
    def report_roots(self) -> tuple[Path, ...]:
        return (self.reports_dir, *self.extra_report_dirs)
