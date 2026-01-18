# DeepGlobeTesting/viewer.py

import os
import geopandas as gpd
import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt

raw_file = "all_segments_v2.gpkg"
#raw_file = "debug_all_segments.gpkg"
road_file = "roads_filtered_v2.gpkg"
#road_file = "debug_roads_filtered.gpkg"


if os.path.exists(road_file):
    vector_file = road_file
else: 
    print("ERROR: Could not find filtered road file")
    exit()

image_file = "campus.tif"

print(f"Reading raw vector file: {raw_file}...")
raw_gdf = gpd.read_file(raw_file)
print(f"Reading vector file: {vector_file}...")
road_gdf = gpd.read_file(vector_file)

print(f"Reading image raster file: {image_file}...")
src = rasterio.open(image_file)


# Plot 
fig, ax = plt.subplots(figsize=(15,15))

# Plot background image
show(src, ax=ax, cmap="gray", alpha=0.5) # Gray so that red roads stand out better

# Plot all segments
raw_gdf.plot(ax=ax, facecolor='none', edgecolor='blue', linewidth=0.5, alpha=0.5, label='Rejected')
# Plot roads
# facecolor = 'none' ensures only see outline
road_gdf.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=2, label='Kept')


plt.title(f"Extraction Result: {len(road_gdf)} Segments Identified")
plt.show()