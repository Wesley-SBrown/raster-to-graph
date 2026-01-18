# DeepGlobeTesting/build_graph.py

import numpy as np
import rasterio
from skimage.morphology import skeletonize
from skimage.measure import label
import networkx as nx
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, convolve
import os

input_mask = "all_segments_v2.tif"
graph_output = "road_network.graphml"

# create custom skeleton to graph function, since sknw dependency errors
def skeleton_to_graph(skeleton):
    """
    Robust way to convert pixel skeleton into NetworkX graph
    
    :param skeleton: pixel skeleton from image
    """

    h, w = skeleton.shape
    skel_int = skeleton.astype(int)

    # Identify intersection points (Nodes)(
    # Rule: pixel == node if has 1 neighbor (endpoint); >2 neighbors == intersection
    # Use a 3x3 convolution to count neighbors
    kernel = np.array([[1,1,1], 
                       [1,0,1], 
                       [1,1,1]]) # sliding window mask to test each point neighborhood
    neighbors = convolve(skel_int, kernel, mode='constant', cval = 0)

    # Mask of intersection points and endpoints
    # (neighbor count * skeleton) only counts pixels that are part of the line
    nodes_mask = skel_int & ((neighbors >= 3) | (neighbors == 1))

    # Identify edges
    # skeleton pixels - nodes = edges
    edges_mask = skel_int ^ nodes_mask

    # Add labels to the components 
    # `node_labels` gives unique ID to each intersection blob
    # `edge_labels` gives unique ID to each road segment
    node_labels, num_nodes = label(nodes_mask, return_num=True, connectivity=2)
    edge_labels, num_edges = label(edges_mask, return_num=True, connectivity=2)

    G = nx.Graph() # Create networkX graph object

    # Add nodes to graph
    # Currently each intersection is a 'blob' so we use the centroid as the coordinate
    node_centroids = {}
    for i in range(1, num_nodes + 1):
        # locate all relavent pixels
        y, x = np.where(node_labels == i)
        cy, cx = np.mean(y), np.mean(x)
        G.add_node(i, pos=(cy, cx))    

    # Connect Edges
    # For each edge segment, determine which node it touches
    for i in range(1, num_edges + 1):
        # Get pixels for edge
        y, x = np.where(edge_labels == i)
        if len(y) == 0: 
            continue
        
        # Check for touching nodes
        # Create temp edge mask for specific edge
        this_edge_mask = (edge_labels == i)
        
        # Dilate the edge by 1 pixel to touch neighbor blobs
        dilated = convolve(this_edge_mask.astype(int), kernel) > 0 # kernel is made up of 1s

        # Determine which node overlaps with the dilated space
        touching_nodes = np.unique(node_labels[dilated & (node_labels > 0)]) # if node exists with mask

        # Calculate length (approx. Euclidian)
        # basic implementation is count of pixels
        length = len(y)

        if len(touching_nodes) == 2:
            # Standard edge connecting two nodes
            u, v = touching_nodes
            G.add_edge(u, v, weight=length, pts=np.column_stack((y, x)))

        elif len(touching_nodes) == 1:
            # Self-loop / dead-end that failed to generate endpoint node
            pass

    return G

def save_clean_graph(G, filename):
    """
    Prepares the graph for GraphML format
    Ensures not complex objects (numpy arrays, tuples) within that break the writer

    :param G: Graph
    :param filename: Output filename
    """
    G_export = G.copy()

    for n, data in G_export.nodes(data=True):
        # Convert position tuple (y, x) to string "y,x"
        if 'pos' in data:
            data['pos_str'] = f"{data['pos'][0]}, {data['pos'][1]}"
            del data['pos']

    for u, v, data in G_export.edges(data=True):
        # Delete pixel path list
        if 'pts' in data:
            del data['pts']

    nx.write_graphml(G_export, filename)
    print(f'Graph saved to: {filename}')

def run_skeletonization():
    print("Starting Skeletonization & Topology...") 

    # Read in raw mask
    print(f"Loading mask: {input_mask}")

    if not os.path.exists(input_mask):
        print(f"ERROR: {input_mask} not found")
        return
    
    with rasterio.open(input_mask) as src:
        # Read first band (first 2D array of pixels in the image stack)
        data = src.read(1)
        # transform = src.transform # Uncomment if plan to export to GeoJSON or ShapeFile / use GPS coords

    # Preprocessing (Smoothing)
    # Blur image slightly to connect broken segments
    print("Smoothing mask to close gaps...")

    # sigma (sd) of 1 closes small gaps between road segments
    smoothed = gaussian_filter(data.astype(float), sigma=1)

    # Re-binarize: anything that is "mostly-white" stays, all else goes
    binary = smoothed > 127 # midpoint threshold of a standard 8-bit grayscale pixel range

    # Skeletonization
    print("Skeletonizing (Collapsing blobs into line)...")
    skeleton = skeletonize(binary)

    # Graph Construction
    print("Converting skeleton into Graph...")

    # Use custom skeleton_to_graph func to turn skeleton into NetworkX Graph
    graph = skeleton_to_graph(skeleton)

    print(f"\nRaw Graph Created: {len(graph.nodes())} nodes, {len(graph.edges())} edges.")

    # Topological Cleaning (pruning of edges)
    # - Remove "short twigs" (driveways) that are unconnected 
    print("Pruning short/disconnected edges...")

    # Simple Pruning: Remove edges shorter than 20 pixels
    long_edges = []
    for (u, v, data) in graph.edges(data = True):
        if data['weight'] > 20: # 20 pixel length threshold
            long_edges.append((u,v))

    # Create a new graph with only long edges
    clean_graph = graph.edge_subgraph(long_edges).copy()

    # Remove isolated nodes left over after pruning
    clean_graph.remove_nodes_from(list(nx.isolates(clean_graph)))

    print(f"\nClean Graph: {len(clean_graph.nodes())} nodes, {len(clean_graph.edges())} edges")

    # Visualization
    print("Visualizing Results...")

    # Draw skeleton (white on black)
    plt.figure(figsize=(12,12))
    plt.imshow(skeleton, cmap="gray")

    # Plot Edges (Green)
    for (u, v, data) in clean_graph.edges(data=True):
        if 'pts' in data:
            pts = data['pts']
            plt.plot(pts[:,1], pts[:,0], color='lime', linewidth=1)
    
    # Plot Nodes (Red)
    for n, data in clean_graph.nodes(data=True):
        if 'pos' in data:
            y, x = data['pos'] # y = row, x = col
            plt.plot(x, y, 'r.', markersize=5)
            
    
    plt.title("Topological Skeletonization of Map (G = Edges, R = Junctions)")
    plt.show()

    # Export
    nx.write_graphml(clean_graph, graph_output)
    print(f"Saved graph to: {graph_output}")

if __name__=='__main__':
    run_skeletonization()