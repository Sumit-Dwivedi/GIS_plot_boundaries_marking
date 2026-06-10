import os
import math
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import shape, mapping, LineString
from shapely.affinity import translate, scale, rotate
from shapely.ops import transform as shp_transform
from pyproj import Transformer
import bhume
from bhume.geo import geom_to_imagery_crs
from rasterio.windows import from_bounds

def align_plot(plot_row, boundaries_src, to_4326_transformer):
    """
    Aligns a plot to the boundary raster using:
    1. Pre-match Area Scaling
    2. Distance-penalized Translation (Grid Search)
    3. Localized Rotation
    """
    plot_number = plot_row['plot_number']
    geom_4326 = plot_row['geometry']
    
    # 1. Load & Project to imagery CRS (EPSG:3857)
    try:
        geom_3857 = geom_to_imagery_crs(boundaries_src, geom_4326)
    except Exception as e:
        return {
            "plot_number": plot_number,
            "geometry": geom_4326,
            "status": "flagged",
            "confidence": 0.0,
            "method_note": f"Projection error: {str(e)}"
        }

    # STEP 1: Pre-match Scaling (Using Legal Area)
    # Check if recorded area differs from map area by >15%
    map_area = plot_row.get('map_area_sqm')
    recorded_area = plot_row.get('recorded_area_sqm')
    
    is_scaled = False
    if pd.notnull(map_area) and map_area > 0 and pd.notnull(recorded_area) and recorded_area > 0:
        ratio = float(recorded_area) / float(map_area)
        if abs(1.0 - ratio) > 0.15:
            # Area scales quadratically with length. 
            # To scale area by `ratio`, we scale lengths by sqrt(ratio).
            scale_factor = math.sqrt(ratio)
            geom_3857 = scale(geom_3857, xfact=scale_factor, yfact=scale_factor, origin='centroid')
            is_scaled = True

    # 2. Local Optimization Window (25m buffer)
    pad_m = 25.0
    minx, miny, maxx, maxy = geom_3857.bounds
    left, bottom, right, top = minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m
    
    # Clip to dataset extent
    dl, db, dr, dt = boundaries_src.bounds
    left, bottom, right, top = max(left, dl), max(bottom, db), min(right, dr), min(top, dt)
    
    if right <= left or top <= bottom:
        return {
            "plot_number": plot_number,
            "geometry": geom_4326,
            "status": "flagged",
            "confidence": 0.0,
            "method_note": "Outside raster extent"
        }

    window = from_bounds(left, bottom, right, top, transform=boundaries_src.transform)
    patch_array = boundaries_src.read(1, window=window).astype(np.float32)
    patch_transform = boundaries_src.window_transform(window)
    
    # Normalize patch values to 0-1
    max_val = patch_array.max()
    if max_val > 0:
        patch_array /= max_val
    
    # 3. Rasterize the Edge for Translation Search
    edge_3857 = geom_3857.boundary.buffer(1.0)
    
    mask = rasterize(
        [(edge_3857, 1)],
        out_shape=patch_array.shape,
        transform=patch_transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8
    )
    
    # STEP 2: Distance-Penalized Grid Search (Translation)
    best_trans_score = -float('inf')
    best_shift = (0, 0)
    best_overlap_score = 0.0
    
    H, W = patch_array.shape
    mask_rows, mask_cols = np.where(mask == 1)
    total_mask_pixels = len(mask_rows)
    
    if total_mask_pixels == 0:
        return {
            "plot_number": plot_number,
            "geometry": geom_4326,
            "status": "flagged",
            "confidence": 0.0,
            "method_note": "Zero-pixel mask"
        }

    # Weight penalty: How much score to deduct per meter moved.
    # A value of 0.5 means moving 10 meters deducts 5 points from the overlap sum.
    # Adjust this based on desired restraint strictness.
    penalty_weight = 0.5 
    
    # pixel resolution in meters
    res_x = abs(patch_transform.a)
    res_y = abs(patch_transform.e)

    for dy in range(-15, 16):
        for dx in range(-15, 16):
            shifted_rows = mask_rows + dy
            shifted_cols = mask_cols + dx
            
            valid = (shifted_rows >= 0) & (shifted_rows < H) & \
                    (shifted_cols >= 0) & (shifted_cols < W)
            
            if not np.any(valid):
                continue
                
            overlap_score = patch_array[shifted_rows[valid], shifted_cols[valid]].sum()
            
            # Distance moved in meters
            dist_m = math.sqrt((dx * res_x)**2 + (dy * res_y)**2)
            
            # Penalized score
            final_score = overlap_score - (dist_m * penalty_weight)
            
            if final_score > best_trans_score:
                best_trans_score = final_score
                best_overlap_score = overlap_score
                best_shift = (dx, dy)
    
    # Apply the best translation
    dx_m = best_shift[0] * patch_transform.a
    dy_m = best_shift[1] * patch_transform.e
    translated_geom = translate(geom_3857, xoff=dx_m, yoff=dy_m)
    
    # STEP 3: Post-Translation Rotation Search
    best_rot_score = best_overlap_score
    best_rot_angle = 0
    best_rotated_geom = translated_geom
    
    # We rotate around the centroid in steps of 3 degrees from -15 to +15.
    # Skip 0 since it is already computed as best_overlap_score
    for angle in range(-15, 16, 3):
        if angle == 0:
            continue
            
        rotated_geom = rotate(translated_geom, angle, origin='centroid')
        rot_edge = rotated_geom.boundary.buffer(1.0)
        
        # We re-rasterize the rotated geometry
        rot_mask = rasterize(
            [(rot_edge, 1)],
            out_shape=patch_array.shape,
            transform=patch_transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8
        )
        
        rot_rows, rot_cols = np.where(rot_mask == 1)
        valid = (rot_rows >= 0) & (rot_rows < H) & (rot_cols >= 0) & (rot_cols < W)
        
        if np.any(valid):
            score = patch_array[rot_rows[valid], rot_cols[valid]].sum()
            if score > best_rot_score:
                best_rot_score = score
                best_rot_angle = angle
                best_rotated_geom = rotated_geom

    # STEP 4: Refined Confidence & Output
    # We use the mask size of the final rotated geometry to calculate confidence.
    final_edge = best_rotated_geom.boundary.buffer(1.0)
    final_mask = rasterize(
        [(final_edge, 1)],
        out_shape=patch_array.shape,
        transform=patch_transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8
    )
    final_mask_pixels = final_mask.sum()
    
    confidence = 0.0
    if final_mask_pixels > 0:
        confidence = min(1.0, float(best_rot_score) / final_mask_pixels)
    
    notes = []
    if is_scaled:
        notes.append("Scaled area")
    if best_shift != (0, 0):
        notes.append(f"Shifted {best_shift[0]},{best_shift[1]}px")
    if best_rot_angle != 0:
        notes.append(f"Rotated {best_rot_angle}deg")
        
    method_note = ", ".join(notes) if notes else "No transformation"
    method_note += f" (conf={confidence:.2f})"
    
    # Revert geometry if confidence is too low, indicating failure.
    if confidence < 0.3:
        return {
            "plot_number": plot_number,
            "geometry": geom_4326,
            "status": "flagged",
            "confidence": float(confidence),
            "method_note": f"Low confidence ({confidence:.2f})"
        }
        
    # Project the corrected geometry back to EPSG:4326
    final_geom_4326 = shp_transform(lambda x, y, z=None: to_4326_transformer.transform(x, y), best_rotated_geom)
    
    return {
        "plot_number": plot_number,
        "geometry": final_geom_4326,
        "status": "corrected",
        "confidence": float(confidence),
        "method_note": method_note
    }

def main():
    village_slug = "Malatavadi"
    village_path = os.path.join("data", village_slug)
    
    print(f"--- BhuMe Boundary Alignment: {village_slug} ---")
    
    village = bhume.io.load(village_path)
    
    if village.boundaries_path is None:
        print("Error: boundaries.tif not found.")
        return

    with rasterio.open(village.boundaries_path) as src:
        to_4326 = Transformer.from_crs(src.crs, 'EPSG:4326', always_xy=True)
        
        results = []
        print(f"Processing {len(village.plots)} plots...")
        
        for idx, row in village.plots.iterrows():
            res = align_plot(row, src, to_4326)
            results.append(res)
            
    results_gdf = gpd.GeoDataFrame(results, crs='EPSG:4326')
    
    output_path = village.dir / "predictions.geojson"
    bhume.io.write_predictions(output_path, results_gdf)
    print(f"Predictions written to {output_path}")
    
    if village.example_truths is not None:
        from bhume.score import score
        print("\n--- Scorecard ---")
        sc = score(results_gdf, village)
        print(sc)
    else:
        print("\nNo ground truth found for self-scoring.")

if __name__ == "__main__":
    main()
