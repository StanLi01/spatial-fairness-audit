# Data

Raw data is **not redistributed in this repository** (large files; freshest-copy-from-source is preferred for public CDC/Census data). Download the three files below and place them in `data/raw/` using the exact filenames shown — the notebooks reference these names directly.

| File | Source | Save as |
|---|---|---|
| PLACES, Census Tract Data, GIS-Friendly Format (2025 release) | [CDC PLACES Data Portal](https://www.cdc.gov/places/tools/data-portal.html) — select **Census Tract** geography, GIS-friendly CSV export | `data/raw/places_tract_2025.csv` |
| CDC/ATSDR Social Vulnerability Index (SVI), 2022, United States | [ATSDR SVI Data & Documentation Download](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html) — select **2022**, geography **United States**, format **CSV** | `data/raw/svi_2022_us.csv` |
| TIGER/Line Cartographic Boundary Files, Census Tracts (2020 vintage boundaries) | [Census Bureau Cartographic Boundary Files](https://www.census.gov/geographies/mapping-files/time-series/geo/carto-boundary-file.html) — national tract shapefile, 1:500,000 | `data/raw/cb_2025_us_tract_500k.{shp,shx,dbf,prj,cpg}` (all shapefile components) |

> **Known limitation (see red-team notes in the paper, §5):** the cartographic (1:500,000 generalized) boundary file is adequate for choropleth mapping but has not yet been validated against full-resolution TIGER/Line geometries for spatial-weights (Queen contiguity) construction. If replicating for a paper submission, consider substituting full-resolution TIGER/Line tract shapefiles for the weights-construction step specifically.

All three sources are U.S. federal/public data and free to download; no API key or account required.
