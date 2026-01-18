# DataGlobeTesting/kaggle_ingestion.py

import kagglehub
import pandas as pd
import shutil
from pathlib import Path

DESTINATION_DIR = Path('DataGlobeTesting/data')

# Ensure the destination directory exists
DESTINATION_DIR.mkdir(parents=True, exist_ok=True)


print("Downloading DeepGlobe Data...")
downloaded_path_str = kagglehub.dataset_download("balraj98/deepglobe-road-extraction-dataset")
downloaded_path = Path(downloaded_path_str)
print(f"Data downloaded to {downloaded_path}")
