# DeepGlobeTesting/street_extraction.py

import os
import geopandas as gpd
from samgeo import SamGeo
import urllib.request
from shapely.geometry import box

# Setup extraction for road tiff using a suburban area
image_url = "https://raw.githubusercontent.com/opengeos/data/main/naip/campus.tif"
input_image = "campus.tif"
#raw_mask = "all_segments_v2.tif"
raw_mask = "debug_raw_mask.tif"
#vector_file = "all_segments_v2.gpkg" # similar to sqlite db format for geo-spacial data
vector_file = "debug_all_segments.gpkg"
#road_file = "roads_filtered_v2.gpkg"
road_file = "debug_roads_filtered.gpkg"

# Download Data from source
def download_data():
    if not os.path.exists(input_image):
        print(f"Downloading new sample data from: {input_image}")
        urllib.request.urlretrieve(image_url, input_image)

def calculate_elongation(geometry) -> int:
    """
    This method is used to mathematically calculate the elongation of shape
    This is used to determine if a selected shape fits the requirements of a "road"
     - qualities would include a long & skinny shape
    
    
    param: geometry: 
    """
    # check if object is passed initially
    if geometry is None: 
        return 0
    
    # Ensure working only with single polygons
    if geometry.geom_type == 'MultiPolygon':
        # Select only the largest polygon
        geometry = max(geometry.geoms, key = lambda a: a.area) 

    
    # Finds tightest fitting box around shape regardless of orientation 
    min_rectangle = geometry.minimum_rotated_rectangle
    coords = list(min_rectangle.exterior.coords)

    # Calculate side lengths 
    # Distance between first and second corners 
    d1 = ((coords[0][0] - coords[1][0])**2 + (coords[0][1] - coords[1][1])**2)**0.5
    # Distance between second and third corners
    d2 = ((coords[1][0] - coords[2][0])**2 + (coords[1][1] - coords[2][1])**2)**0.5

    width = min(d1, d2)
    length = max(d1, d2)

      
    if length == 0: return 0

    # Return elongation ratio (Aspect Ratio = width / length)
    return 1 - (width / length) 

def road_extraction():
    print("Beginning Phase 1 of Road Extraction (Grid)....")
    download_data()

    # Initialize SAM with Grid parameters 
    # 'vit_b' is used for speed - (Vision Transformer-Base backbone model)
    # 'points_per_side=32' creates a 32x32 grid to force segmentation everywhere
    print("Initializing SAM with Grid Parameters...")
    sam = SamGeo(
        model_type='vit_b',
        automatic=True,
        sam_kwargs={
            "points_per_side": 64, # More = finer grid
            "pred_iou_thresh": 0.80, # A filtering threshold in [0,1], using the model’s predicted mask quality.
            "stability_score_thresh": 0.85, # A filtering threshold in [0,1], used to binarize the model’s mask predictions.
            "crop_n_layers": 1, # mask prediction on crops of the image, each layer has 2**i_layer number of image crops.
            "crop_n_points_downscale_factor": 2, # Num of points-per-side sampled in layer n, scaled down by crop_n_points_downscale_factor**n.
            "min_mask_region_area": 50, # Postprocessing will be applied to remove disconnected regions and holes in masks with area smaller than min_mask_region_area. Requires opencv.
        }
    )

    # Generate Mask
    if not os.path.exists(raw_mask):
        print("Running SAM inference...")
        sam.generate(input_image, raw_mask, batch=True, foreground=True)

    # Vectorize
    print("Vectorizing...")
    sam.tiff_to_gpkg(raw_mask, vector_file, simplify_tolerance=None)

    # Filter
    print("Filter for road-like geometries...")
    gdf = gpd.read_file(vector_file)
    initial_count = len(gdf)

    # Explode MultiPolygons to ensure clean geomety 
    gdf = gdf.explode(index_parts=True)

    # Calculate metrics 
    gdf['area'] = gdf.geometry.area
    gdf['elongation_ratio'] = gdf.geometry.apply(calculate_elongation)

    # Filter Logic:
    # 1. Elongation Ratio > 0.7 (Very skinny)
    # Area > 200 (Not small debris)
    # Area < 50000 (Not the huge background bounding box)
    road_candidates = gdf[
        (gdf["elongation_ratio"] > 0.7) &
        (gdf["area"] > 100) & # lower number allows for capturing fragmented road bits
        (gdf["area"] < 50000)
    ].copy()

    print(f"Total Segments: {initial_count}")
    print(f"Roads preserved: {len(road_candidates)}")


    if len(road_candidates) == 0:
        print("WARNING: No roads found, try lowering the elongation ratio threshold")
    
    else:
        road_candidates.to_file(road_file, driver="GPKG")
        print(f"Saved to: {road_file}")

if __name__=="__main__":
    road_extraction()