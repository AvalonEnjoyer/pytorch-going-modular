import os
from pathlib import Path
import zipfile
import requests

root_dir = Path("data/")
data_dir = root_dir/"pizza_steak_sushi"
zip_file = root_dir/"pizza_steak_sushi.zip"

if data_dir.exists():
  print("pizza_steak_sushi already downloaded.... Skipping download")
else:
  # Create directory if it does not exist
  if not root_dir.exists():
    root_dir.mkdir(parents=True,
                  exist_ok=True)

  # Download the zip file
  with open(zip_file,"wb") as f:
    print(f"Downloading pizza_steak_sushi.zip")
    request = requests.get("https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip")
    f.write(request.content)

  # Extract the zip file to the data_dir folder
  with zipfile.ZipFile(zip_file, "r") as zip_ref:
    print(f"Unzipping pizza, steak, sushi data...")
    zip_ref.extractall(data_dir)

  # Remove zip files
  os.remove(zip_file)
