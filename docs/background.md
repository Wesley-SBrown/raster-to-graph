# Raster to Graph Pipeline Project
=======================================

This project aims to solve a niche issue within GIS and Graph mapping systems wherein legacy maps are saved and found solely in plain pdf/image formats and lack the layers of important information that are usually found in `.shapefile`'s. 

## Objective

Contruct an automated pipeline that ingests unstructed map imagery (Satellite, Historical, CAD, etc.) and converts it into a mathematically valid, topologically correct graph network (Nodes & Edges) for routing and analysis.

### Core Transformation

The vision is to take an input "dead" pixel image then output a interactive, navigable graph, wherein algorithims such as Dijksta's Shortest Path (among others) can be run.

