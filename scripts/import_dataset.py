"""Import the gold dataset used for this project from kaggle to the /data/raw repository."""

from pathlib import Path
import kaggle

def download_dataset_from_kaggle(ds_name: str, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {ds_name}...")

    kaggle.api.dataset_download_files(
        ds_name,
        path=str(output_dir),
        unzip=True,
    )

    print("Done")

def main():
    ROOT_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = ROOT_DIR / "data"

    download_dataset_from_kaggle(
        "somyaagarwal69/gold-forecasting",
        DATA_DIR / "raw",
    )

if __name__ == "__main__":
    main()