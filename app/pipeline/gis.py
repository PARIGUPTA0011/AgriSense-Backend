from pathlib import Path
import math, random
import numpy as np
import pandas as pd

from rasterio.transform import from_origin
from rasterio.crs import CRS
import rasterio
from shapely.geometry import Point, LineString, Polygon, box
import geopandas as gpd
from scipy import ndimage as ndi

from ..config import RAST, VECT, TAB

# ---------- Synthetic data generation ----------
def normalize01(a):
    a = a.astype("float32")
    a -= np.nanmin(a)
    return (a / (np.nanmax(a) + 1e-9)).clip(0,1)

def write_raster(arr, path: Path, bbox, res_deg=0.005):
    minx, miny, maxx, maxy = bbox
    width  = max(1, int(round((maxx - minx)/res_deg)))
    height = max(1, int(round((maxy - miny)/res_deg)))
    transform = from_origin(minx, maxy, res_deg, res_deg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff",
        height=height, width=width, count=1, dtype="float32",
        crs=CRS.from_epsg(4326), transform=transform, compress="LZW"
    ) as dst:
        dst.write(arr.astype("float32"), 1)
    return transform, height, width

def generate_synthetic(bbox, res_deg=0.005):
    minx, miny, maxx, maxy = bbox
    W = max(1, int(round((maxx - minx)/res_deg)))
    H = max(1, int(round((maxy - miny)/res_deg)))
    yy, xx = np.mgrid[0:H, 0:W]

    eo  = normalize01(0.5 + 0.3*np.sin(xx/12.0) + 0.2*np.cos(yy/15.0))
    dem = normalize01(300 + 200*np.sin(xx/20.0) + 500*np.cos(yy/17.0)) * 900

    write_raster(eo,  RAST/"eo.tif",  bbox, res_deg)
    write_raster(dem, RAST/"dem.tif", bbox, res_deg)

    # vectors
    def rl(): return random.uniform(minx, maxx)
    def rb(): return random.uniform(miny, maxy)

    points = [Point(rl(), rb()) for _ in range(25)]
    gpd.GeoDataFrame({"type":["well"]*25}, geometry=points, crs="EPSG:4326")\
       .to_file(VECT/"points.geojson", driver="GeoJSON")

    lines = []
    for _ in range(12):
        x0, y0 = rl(), rb()
        x1, y1 = x0 + random.uniform(-0.2, 0.2), y0 + random.uniform(-0.2, 0.2)
        lines.append(LineString([(x0,y0),(x1,y1)]))
    gpd.GeoDataFrame({"type":["road"]*12}, geometry=lines, crs="EPSG:4326")\
       .to_file(VECT/"lines.geojson", driver="GeoJSON")

    polys = []
    for _ in range(8):
        cx, cy = rl(), rb()
        r = random.uniform(0.05, 0.12)
        polys.append(Point(cx,cy).buffer(r, resolution=32))
    gpd.GeoDataFrame({"type":["farm"]*8}, geometry=polys, crs="EPSG:4326")\
       .to_file(VECT/"polygons.geojson", driver="GeoJSON")

    df = pd.DataFrame({
        "district":["Demo"],
        "land_area_km2":[(maxx-minx)*(maxy-miny)*(111**2)],
        "forest_area_pct":[random.uniform(10,40)],
        "rainfall_mm":[random.uniform(500,1200)],
        "soil":["loam"]
    })
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB/"district_stats.csv", index=False)

def read_raster(path: Path):
    ds = rasterio.open(path)
    arr = ds.read(1).astype("float32")
    return ds, arr

def slope_from_dem(dem_ds, dem):
    t = dem_ds.transform
    res_x, res_y = t.a, -t.e
    lat_mid = (dem_ds.bounds.bottom + dem_ds.bounds.top) / 2.0
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat_mid))
    dz_dx = np.gradient(dem, axis=1) / (res_x * m_per_deg_lon + 1e-9)
    dz_dy = np.gradient(dem, axis=0) / (res_y * m_per_deg_lat + 1e-9)
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype("float32")
    return slope

def rasterize_geoms(geoms, out_shape, transform):
    from rasterio import features
    return features.rasterize([(g,1) for g in geoms], out_shape=out_shape, transform=transform, fill=0, dtype="uint8")

def distance_to_geoms_km(geoms, out_shape, transform, lat_mid):
    if not geoms:
        return np.ones(out_shape, dtype="float32") * 1e3
    mask = rasterize_geoms(geoms, out_shape, transform)
    dist_px = ndi.distance_transform_edt(1 - (mask>0))
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat_mid))
    km_per_px = transform.a * m_per_deg_lon / 1000.0
    return dist_px * km_per_px

def aoi_chip(ds, arr, bbox):
    win = rasterio.windows.from_bounds(*bbox, transform=ds.transform)
    chip = ds.read(1, window=win).astype("float32")
    transform = ds.window_transform(win)
    return chip, transform

def summarize_gis(aoi_bbox):
    eo_ds, eo = read_raster(RAST/"eo.tif")
    dem_ds, dem = read_raster(RAST/"dem.tif")
    chip_eo, t_chip = aoi_chip(eo_ds, eo, aoi_bbox)
    chip_dem, _   = aoi_chip(dem_ds, dem, aoi_bbox)
    slope = slope_from_dem(dem_ds, chip_dem)

    H, W = chip_eo.shape
    lat_mid = (aoi_bbox[1]+aoi_bbox[3]) / 2.0

    pts = gpd.read_file(VECT/"points.geojson")
    lns = gpd.read_file(VECT/"lines.geojson")
    polys = gpd.read_file(VECT/"polygons.geojson")

    AOI = gpd.GeoDataFrame(geometry=[box(*aoi_bbox)], crs="EPSG:4326")
    pts_aoi   = gpd.overlay(pts, AOI, how="intersection")
    lns_aoi   = gpd.overlay(lns, AOI, how="intersection")
    polys_aoi = gpd.overlay(polys, AOI, how="intersection")

    dist_pts_km = distance_to_geoms_km(list(pts_aoi.geometry), (H,W), t_chip, lat_mid)
    dist_lns_km = distance_to_geoms_km(list(lns_aoi.geometry), (H,W), t_chip, lat_mid)

    f = {
        "eo_mean": float(np.nanmean(chip_eo)),
        "slope_mean": float(np.nanmean(slope)),
        "dist_point_min_km": float(np.nanmin(dist_pts_km)) if np.isfinite(dist_pts_km).any() else 1e3,
        "dist_line_min_km": float(np.nanmin(dist_lns_km)) if np.isfinite(dist_lns_km).any() else 1e3,
        "points_in_aoi": int(len(pts_aoi)),
        "lines_in_aoi": int(len(lns_aoi)),
        "polys_in_aoi": int(len(polys_aoi))
    }

    if len(polys_aoi):
        area_aoi = AOI.to_crs(3857).area.iloc[0]
        area_polys = polys_aoi.to_crs(3857).area.sum()
        f["farm_cover_pct"] = float((area_polys/area_aoi)*100.0)
    else:
        f["farm_cover_pct"] = 0.0

    return f, chip_eo, slope, dist_pts_km, dist_lns_km, t_chip

def tabular_stats():
    import pandas as pd
    return pd.read_csv(TAB/"district_stats.csv").iloc[0].to_dict()
