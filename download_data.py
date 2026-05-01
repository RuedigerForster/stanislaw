"""Download and extract the stanislaw training dataset from Zenodo."""

import urllib.request
import zipfile
from pathlib import Path

ZENODO_DOI   = "10.5281/zenodo.19946728"
DOWNLOAD_URL = "https://zenodo.org/records/19946728/files/Grob_mix_replicate_injections_GC_FID.zip"
ZIP_NAME     = "Grob_mix_replicate_injections_GC_FID.zip"
DATA_DIR     = Path(__file__).parent / "data"


def download(url: str, dest: Path) -> None:
    print(f"Downloading {dest.name} ...")
    last_pct = [-1]
    def _progress(count, block, total):
        pct = min(100, count * block * 100 // total)
        if pct != last_pct[0] and pct % 10 == 0:
            print(f"  {pct}%")
            last_pct[0] = pct
    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print("  done.")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / ZIP_NAME

    if not zip_path.exists():
        download(DOWNLOAD_URL, zip_path)
    else:
        print(f"{ZIP_NAME} already present, skipping download.")

    print(f"Extracting to {DATA_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
