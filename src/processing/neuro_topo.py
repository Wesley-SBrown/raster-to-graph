# DeepGlobeTesting/neuro_topo.py

import os
import sys
import torch
import rasterio
from samgeo import SamGeo
import matplotlib.pyplot as plt
import urllib.request

# Check system setup & config

def check_system():
    print("#1 System Diagnostics:")

    print(f"Python: {sys.version.split()[0]}")

    # Check GDAL/Rasterio
    try: 
        print(f"Rasterio: {rasterio.__version__}")

    except Exception as e:
        print(f"FAIL: Rasterio is not functioning: {e}")
        return False
    
    # Check GPU
    gpu_avilable = torch.cuda.is_available()
    print(f"GPU available: {gpu_avilable}")

    if gpu_avilable:
        print(f"Device name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    else:
        print(f"No GPU found, running on CPU - workflow will be flow but still work")

    return True

def run_test():
    print("\nRunning SAM Test (Download & Segmentation)...")

    # Define PATHs
    image_url = "https://raw.githubusercontent.com/opengeos/data/main/naip/buildings.tif"
    local_image = "satellite_sample.tif"
    output_mask = "mask_output.tif"

    # Initialize Model (download weights)
    print("Initializing SAM (Model: vit_b)...")
    try:
        sam = SamGeo(
            model_type='vit_b',
            automatic=True,
            sam_kwargs=None
        )
    except Exception as e:
        print(f"FAIL: Could not initialize SAM: {e}")
        return
    
    # Download data
    if not os.path.exists(local_image):
        try:
            print(f"Downloading sample image...")
            urllib.request.urlretrieve(image_url, local_image)
        except Exception as e:
            print(f"FAIL: Could not download sample image")
            return
    # Run Inference
    print("Running Segmentation...")
    try:
        sam.generate(local_image, output_mask, batch=True, foreground=True)
        print(f"SUCCESS: Segmentation complete! Output saved to: {output_mask}")
    except Exception as e:
        print(f"FAIL: Inference failed: {e}")
        return
    
    print("Test complete!")

if __name__=="__main__":
    if check_system():
        run_test()
