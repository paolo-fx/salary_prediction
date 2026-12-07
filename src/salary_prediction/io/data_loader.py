"""Download/load UCI Adult data. No hidden file I/O in model functions."""
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd
from salary_prediction.commons.constants import COLUMNS

ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"


def download_adult(destination: Path, url: str = ADULT_URL) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        try:
            urlretrieve(url, destination)
        except Exception as exc:
            destination.unlink(missing_ok=True)
            raise RuntimeError(
                f"Unable to download Census Adult from {url}. "
                f"Download adult.data manually and save as {destination}."
            ) from exc
    if destination.stat().st_size == 0:
        raise ValueError(f"Raw dataset is empty: {destination}")
    return destination


def load_adult(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw dataset: {path}")
    df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True,
                     na_values=["?", " ?", "", "nan"], comment="|")
    if df.empty or df.shape[1] != len(COLUMNS):
        raise ValueError("Adult dataset must contain 15 columns and at least one row")
    return df
