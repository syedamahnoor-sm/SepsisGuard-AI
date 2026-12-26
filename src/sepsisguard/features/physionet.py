"""Training-fitted transformations for the PhysioNet research feature schema."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_physionet_preprocessor(*, scale: bool = False) -> Pipeline:
    """Use inside an estimator pipeline fitted exclusively on training patients."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler() if scale else "passthrough"),
        ]
    )
