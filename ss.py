import os
import csv
import tkinter as tk
from PIL import Image, ImageTk
import cv2
import numpy as np
from sampletest import from_wraped_board  # your predictor

RAW_DIR = "cropped_images"
PIECES_DIR = "chess.com pieces"  # folder with wp.png, bp.png, etc.

PIECE_NAMES = {
    "P": "wp", "N": "wn", "B": "wb", "R": "wr", "Q": "wq", "K": "wk",
    "p": "bp", "n": "bn", "b": "bb", "r": "br", "q": "bq", "k": "bk"
}
SQUARE_SIZE = 64
CSV_FILE = "saved_fens.csv"

class ChessBoardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FEN Loader & Editor")
        self.images = sorted([os.path.join(RAW_DIR, f) for f in os.listdir(RAW_DIR)
                              if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        self.index = 0
        self.board_state = [["" for _ in range(8)] for _ in range(8)]
        self.selected_piece = None  # tray piece to place

        self._load_piece_images()

        # Frames
        self.left_frame = tk.Frame(root)
        self.left_frame.pack(side="left", padx=10, pady=10)
        self.right_frame = tk.Frame(root)
        self.right_frame.pack(side="left", padx=10, pady=10)

        # Image display
        self.filename_label = tk.Label(self.left_frame, font=("Arial", 14, "bold"))
        self.filename_label.pack()
        self.image_label = tk.Label(self.left_frame)
        self.image_label.pack()

        # Board
        self.canvas = tk.Canvas(self.right_frame, width=8*SQUARE_SIZE, height=8*SQUARE_SIZE)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_board_click)

        # Tray
        self.tray_frame = tk.Frame(self.right_frame)
        self.tray_frame.pack(pady=5)
        self._build_tray()

        # Buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack(side="bottom", pady=10)
        tk.Button(btn_frame, text="Prev", command=self.prev_image).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Next", command=self.next_image).pack(side="left", padx=5)

        self.load_current_image()

    def _load_piece_images(self):
        self.piece_imgs = {}
        for symbol, fname in PIECE_NAMES.items():
            img = Image.open(os.path.join(PIECES_DIR, fname + ".png")).resize((SQUARE_SIZE, SQUARE_SIZE))
            self.piece_imgs[symbol] = ImageTk.PhotoImage(img)
        # Trash icon
        trash = Image.open(os.path.join(PIECES_DIR, "trash.png")).resize((SQUARE_SIZE, SQUARE_SIZE))
        self.trash_img = ImageTk.PhotoImage(trash)

    def _build_tray(self):
        # White pieces
        for p in ["K", "Q", "R", "B", "N", "P"]:
            tk.Button(self.tray_frame, image=self.piece_imgs[p], command=lambda s=p: self.select_piece(s)).pack(side="left")
        # Black pieces
        for p in ["k", "q", "r", "b", "n", "p"]:
            tk.Button(self.tray_frame, image=self.piece_imgs[p], command=lambda s=p: self.select_piece(s)).pack(side="left")
        # Trash
        tk.Button(self.tray_frame, image=self.trash_img, command=lambda: self.select_piece("")).pack(side="left")

    def select_piece(self, symbol):
        self.selected_piece = symbol

    def draw_board(self):
        self.canvas.delete("all")
        for r in range(8):
            for c in range(8):
                color = "#EEEED2" if (r+c) % 2 == 0 else "#769656"
                self.canvas.create_rectangle(c*SQUARE_SIZE, r*SQUARE_SIZE,
                                             (c+1)*SQUARE_SIZE, (r+1)*SQUARE_SIZE, fill=color)
                piece = self.board_state[r][c]
                if piece:
                    self.canvas.create_image(c*SQUARE_SIZE, r*SQUARE_SIZE, anchor="nw", image=self.piece_imgs[piece])

    def on_board_click(self, event):
        col = event.x // SQUARE_SIZE
        row = event.y // SQUARE_SIZE
        if self.selected_piece is not None:
            self.board_state[row][col] = self.selected_piece
            self.draw_board()

    def fen_to_board(self, fen):
        rows = fen.split()[0].split("/")
        self.board_state = []
        for row in rows:
            r = []
            for char in row:
                if char.isdigit():
                    r.extend([""] * int(char))
                else:
                    r.append(char)
            self.board_state.append(r)

    def board_to_fen(self):
        fen_rows = []
        for r in self.board_state:
            empty = 0
            fen_row = ""
            for cell in r:
                if cell == "":
                    empty += 1
                else:
                    if empty > 0:
                        fen_row += str(empty)
                        empty = 0
                    fen_row += cell
            if empty > 0:
                fen_row += str(empty)
            fen_rows.append(fen_row)
        return "/".join(fen_rows) + " w - - 0 1"

    def save_fen_to_csv(self):
        fen = self.board_to_fen()
        filename = os.path.basename(self.images[self.index])
        # Load existing CSV into dict
        data = {}
        if os.path.exists(CSV_FILE):
            with open(CSV_FILE, newline="") as f:
                reader = csv.reader(f)
                data = {rows[0]: rows[1] for rows in reader if rows}
        # Update entry
        data[filename] = fen
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            for k, v in data.items():
                writer.writerow([k, v])
        print(f"Saved to CSV: {filename} -> {fen}")

    def load_current_image(self):
        img_path = self.images[self.index]
        self.filename_label.config(text=os.path.basename(img_path))

        pil_img = Image.open(img_path).convert("RGB")
        np_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        predicted_fen = from_wraped_board(np_img)
        print("Predicted FEN:", predicted_fen)

        self.fen_to_board(predicted_fen)
        self.draw_board()

        display_img = pil_img.resize((300, 300))
        self.tk_img = ImageTk.PhotoImage(display_img)
        self.image_label.config(image=self.tk_img)

        self.save_fen_to_csv()  # Save immediately on load

    def prev_image(self):
        self.save_fen_to_csv()
        self.index = (self.index - 1) % len(self.images)
        self.load_current_image()

    def next_image(self):
        self.save_fen_to_csv()
        self.index = (self.index + 1) % len(self.images)
        self.load_current_image()


if __name__ == "__main__":
    root = tk.Tk()
    app = ChessBoardApp(root)
    root.mainloop()
