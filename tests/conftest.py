from __future__ import annotations

import pandas as pd
import pytest

from sepsis_synth import GeneratorConfig, generate_dataset, generate_patient_data


@pytest.fixture
def small_config() -> GeneratorConfig:
    return GeneratorConfig(n_patients=20, hours=24, seed=123, missing_rate=0.1)


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """Small dataset with no missing values or artifacts."""
    return generate_patient_data(
        GeneratorConfig(n_patients=10, hours=12, seed=1, missing_rate=0.0, abnormal_rate=0.0)
    )


@pytest.fixture
def dataset(small_config):
    return generate_dataset(small_config)


# --- Phase 6 (explainability): one small cohort and lazily fitted artifacts, shared ---


@pytest.fixture(scope="session")
def xai_data():
    from dataclasses import replace

    from sepsis_synth.experiment import PHASE3_GENERATOR
    from sepsis_synth.explain_models import prepare_data

    return prepare_data(replace(PHASE3_GENERATOR, n_patients=70, hours=36), seed=5)


@pytest.fixture(scope="session")
def xai_artifacts(xai_data):
    """``get(name)`` fits (once per session) a calibrated artifact for ``name``."""
    from sepsis_synth.explain_models import fit_artifact

    cache: dict = {}

    def get(name: str):
        if name not in cache:
            cache[name] = fit_artifact(name, xai_data, seed=5, cv_folds=2)
        return cache[name]

    return get


@pytest.fixture(scope="session")
def api_base(tmp_path_factory):
    """Phase 7: one trained data directory per session (models with and without
    provenance, text model, IQR fences, fixture reports). Copy it before mutating."""
    from api_support import build_base

    return build_base(tmp_path_factory.mktemp("api_base") / "data")


@pytest.fixture
def api_env(api_base, tmp_path):
    """A private copy of the base data directory plus settings and an app factory."""
    from api_support import LIMITS, copy_env
    from sepsis_synth.api.app import create_app
    from sepsis_synth.api.config import Settings

    root = copy_env(api_base["root"], tmp_path / "data")

    class Env:
        data = api_base["data"]

        def __init__(self) -> None:
            self.root = root
            self.settings = Settings(data_dir=root, **LIMITS)

        def app(self, **overrides):
            from dataclasses import replace

            return create_app(replace(self.settings, **overrides))

    return Env()


@pytest.fixture
def client(api_env):
    from fastapi.testclient import TestClient

    with TestClient(api_env.app()) as c:
        yield c


@pytest.fixture(scope="session")
def xai_background(xai_data):
    from sepsis_synth.explain_shap import sample_background

    return sample_background(xai_data.splits.train, 60, 5)
