import networkx as nx
import rasterio
import geopandas as gpd
from shapely.geometry import Point, LineString, mapping

# Define file paths
input_graph = "road_network.graphml"
input_image = "campus.tif"
output_geojson = "final_road_network.geojson"

def run_georeferencing():
    print("Starting Georeferencing...")

    # Load pixel graph
    print(f"Loading pixel graph: {input_graph}...")
    G = nx.read_graphml(input_graph)

    # Load the image transform
    print(f"Loading GeoTransform from: {input_image}...")

    with rasterio.open(input_image) as src:
        transform = src.transform
        crs = src.crs
        print(f"CRS found: {crs}")

    # Convert nodes
    print("Converting nodes to lat/lon")
    node_geometry = []
    node_ids = []

    # Create reference map of node ids to coords to map edges to later
    real_coords = {}

    