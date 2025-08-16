"""Takes all thee raw_pics and pics_analysis_csv.csv then saves as tiles in tiles_raw"""

import os
import cv2
import csv
import ast
import pandas as pd

# ===== CONFIG =====
BOARD_SIDE = 512
OUTPUT_FOLDER = "tiles_raw"
IMAGES_FOLDER = "raw_pics"  # Where your JPGs are stored
CSV_PATH = "pics_analysis_csv.csv"

# Create output folder if not exists
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ===== FUNCTIONS =====
def warp_image_by_relative_coords(image, rel_coords):
    """Warps image to a square board based on relative coordinates."""
    h, w = image.shape[:2]

    # Try dict-based coords, fallback to list-based coords
    try:
        pts_src = [
            [rel_coords[0]['x'] * w, rel_coords[0]['y'] * h],
            [rel_coords[1]['x'] * w, rel_coords[1]['y'] * h],
            [rel_coords[2]['x'] * w, rel_coords[2]['y'] * h],
            [rel_coords[3]['x'] * w, rel_coords[3]['y'] * h],
        ]
    except Exception:
        pts_src = [
            [rel_coords[0][0] * w, rel_coords[0][1] * h],
            [rel_coords[1][0] * w, rel_coords[1][1] * h],
            [rel_coords[2][0] * w, rel_coords[2][1] * h],
            [rel_coords[3][0] * w, rel_coords[3][1] * h],
        ]

    pts_src = np.array(pts_src, dtype=np.float32)

    pts_dst = np.array([
        [0, 0],
        [BOARD_SIDE - 1, 0],
        [BOARD_SIDE - 1, BOARD_SIDE - 1],
        [0, BOARD_SIDE - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(image, matrix, (BOARD_SIDE, BOARD_SIDE))

    return warped

def slice_tiles(warped, board_index):
    """Slices warped board into 8x8 tiles and saves them."""
    tile_size = warped.shape[0] // 8
    for row in range(8):
        for col in range(8):
            y1, y2 = row * tile_size, (row + 1) * tile_size
            x1, x2 = col * tile_size, (col + 1) * tile_size
            tile = warped[y1:y2, x1:x2]
            filename = f"tile_{board_index}_{row}_{col}.png"
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, filename), tile)

# ===== MAIN =====
if __name__ == "__main__":
    import numpy as np

    # Load CSV
    df = pd.read_csv(CSV_PATH)

    # Ask start row
    start_row = int(input(f"CSV loaded with {len(df)} rows. Start from row index: "))

    # Process
    for idx in range(start_row, len(df)):
        row = df.iloc[idx]
        img_path = os.path.join(IMAGES_FOLDER, f"{row['image_name']}.jpg")

        if not os.path.exists(img_path):
            print(f"[WARN] Image not found: {img_path}")
            continue

        # Read coords from CSV (string → list)
        try:
            coords = ast.literal_eval(row['coords'])
        except Exception as e:
            print(f"[ERROR] Failed to parse coords for row {idx}: {e}")
            continue

        # Load image
        image = cv2.imread(img_path)
        if image is None:
            print(f"[ERROR] Could not read image: {img_path}")
            continue

        # Warp
        warped = warp_image_by_relative_coords(image, coords)

        # Slice tiles
        slice_tiles(warped, idx)

        print(f"[OK] Processed row {idx} -> {row['image_name']}")

    print("\n✅ All done!")
