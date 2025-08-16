# new_getter_simple.py
"""
    Takes cropped chessboards from pics folder and splits them into 64 tiles in tiles_raw
"""
import cv2
import os

INPUT_FOLDER = "cropped_images"
OUTPUT_FOLDER = "tiles_raw"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def slice_tiles(board_img, board_index):
    tile_size = board_img.shape[0] // 8  # works if board is square
    for row in range(8):
        for col in range(8):
            y1, y2 = row * tile_size, (row + 1) * tile_size
            x1, x2 = col * tile_size, (col + 1) * tile_size
            tile = board_img[y1:y2, x1:x2]
            filename = f"tile_{board_index}_{row}_{col}.png"
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, filename), tile)

def process_all_images():
    for fname in sorted(os.listdir(INPUT_FOLDER)):
        if not fname.lower().endswith((".jpg", ".png")):
            continue
        board_index = os.path.splitext(fname)[0]
        image = cv2.imread(os.path.join(INPUT_FOLDER, fname))
        
        slice_tiles(image, board_index)

if __name__ == "__main__":
    process_all_images()
