import os
import csv
import pandas as pd

# === CONFIGURATION ===
csv_file = "saved_fens.csv"       # Your original CSV with FENs and flags
tile_folder = "tiles_raw"
output_csv = "labels.csv"

# Map FEN char → piece label (with color for real pieces only)
piece_map = {
    'p': 'b_pawn', 'r': 'b_rook', 'n': 'b_knight', 'b': 'b_bishop',
    'q': 'b_queen', 'k': 'b_king',
    'P': 'w_pawn', 'R': 'w_rook', 'N': 'w_knight', 'B': 'w_bishop',
    'Q': 'w_queen', 'K': 'w_king'
}

# Ghost piece layout — no color prefix
ghost_map = {
    'p': 'pawn', 'r': 'rook', 'n': 'knight', 'b': 'bishop',
    'q': 'queen', 'k': 'king',
    'P': 'pawn', 'R': 'rook', 'N': 'knight', 'B': 'bishop',
    'Q': 'queen', 'K': 'king'
}

# Standard chess setup for ghost pieces
row0 = list("RNBQKBNR")
row1 = list("PPPPPPPP")
row6 = list("pppppppp")
row7 = list("rnbqkbnr")

def fen_to_grid(fen):
    """Convert FEN to 2D array of pieces/empties."""
    board = []
    rows = fen.split(' ')[0].split('/')
    for row in rows:
        row_data = []
        for ch in row:
            if ch.isdigit():
                row_data.extend([''] * int(ch))
            else:
                row_data.append(ch)
        board.append(row_data)
    return board

# === Step 1: Load CSV ===
df = pd.read_csv(csv_file)

labels = []

# === Step 2: Process each row ===
for idx, row in df.iterrows():
    fen=row['fen']

    if pd.isna(fen):
        print(f"[WARN] Missing FEN for row {idx}, skipping...")
        continue

    grid = fen_to_grid(fen)

    # === Step 3: Generate labels for each tile ===
    for r in range(8):
        for c in range(8):
            piece = grid[r][c]
            square_color = 'white' if (r + c) % 2 == 0 else 'black'

            if piece != '':
                label = f"{piece_map[piece]}_on_{square_color}"
            else:
                ghost_char = None
                if r == 0:
                    ghost_char = row0[c]
                elif r == 1:
                    ghost_char = row1[c]
                elif r == 6:
                    ghost_char = row6[c]
                elif r == 7:
                    ghost_char = row7[c]

                if ghost_char:
                    label = f"ghost_{ghost_map[ghost_char]}_on_{square_color}"
                else:
                    label = f"empty_{square_color}"

            filename = f"tile_{idx+1}_{r}_{c}.png"  # Matches previous tiling script's naming
            labels.append((filename, label))

# === Step 4: Save labels.csv ===
with open(output_csv, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "label"])
    writer.writerows(labels)

print(f"✅ Done! Labels saved in {output_csv}")
