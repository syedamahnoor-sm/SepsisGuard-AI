"""Phase 1 smoke tests: project structure, package import, configuration."""

import tomllib
import unittest

import sepsisguard
from sepsisguard import paths
from sepsisguard.config import Config, SplitConfig, load_config

REQUIRED_DIRS = [
    "configs", "docs", "src/sepsisguard", "backend/sepsisguard_api", "frontend",
    "notebooks", "scripts", "tests", "data/synthetic", "data/restricted",
    "artifacts/models", "artifacts/runs", "reports/figures",
]
REQUIRED_FILES = [
    "README.md", ".gitignore", "pyproject.toml", ".python-version", "configs/default.toml",
    "docs/ARCHITECTURE.md", "docs/ROADMAP.md", "docs/EVALUATION_PROTOCOL.md",
    "data/restricted/README.md",
]
SUBPACKAGES = ["data", "features", "models", "evaluation", "unsupervised", "explain", "nlp",
               "tracking"]


class TestStructure(unittest.TestCase):
    def test_required_dirs_exist(self):
        for d in REQUIRED_DIRS:
            self.assertTrue((paths.PROJECT_ROOT / d).is_dir(), d)

    def test_required_files_exist(self):
        for f in REQUIRED_FILES:
            self.assertTrue((paths.PROJECT_ROOT / f).is_file(), f)

    def test_subpackages_import(self):
        import importlib
        for name in SUBPACKAGES:
            importlib.import_module(f"sepsisguard.{name}")

    def test_pyproject_targets_python_312(self):
        with open(paths.PROJECT_ROOT / "pyproject.toml", "rb") as fh:
            meta = tomllib.load(fh)
        self.assertEqual(meta["project"]["requires-python"], ">=3.12,<3.13")
        self.assertNotIn("license", meta["project"])  # no license without approval

    def test_gitignore_protects_sensitive_paths(self):
        text = (paths.PROJECT_ROOT / ".gitignore").read_text()
        for pattern in ["data/restricted/**", "artifacts/**", ".venv/", ".env", "*.psv"]:
            self.assertIn(pattern, text)

    def test_restricted_dir_holds_no_data(self):
        # Phase 1 must not contain real patient data.
        files = [p.name for p in paths.RESTRICTED_DATA_DIR.iterdir() if p.is_file()]
        self.assertEqual(files, ["README.md"])

    def test_disclaimer_present(self):
        self.assertIn("not a clinically validated medical device", sepsisguard.DISCLAIMER)


class TestConfig(unittest.TestCase):
    def test_default_config_loads(self):
        cfg = load_config()
        self.assertEqual(cfg.data.source, "synthetic")
        self.assertEqual(cfg.evaluation.primary_metric, "pr_auc")
        self.assertIn("specificity", cfg.evaluation.metrics)

    def test_invalid_split_rejected(self):
        with self.assertRaises(ValueError):
            Config(split=SplitConfig(test_fraction=0.6, validation_fraction=0.5))

    def test_unknown_source_rejected(self):
        from sepsisguard.config import DataConfig
        with self.assertRaises(ValueError):
            Config(data=DataConfig(source="some_other_dataset"))


if __name__ == "__main__":
    unittest.main()
