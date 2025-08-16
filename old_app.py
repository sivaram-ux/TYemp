import socket
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.staticfiles import StaticFiles
import qrcode
import uvicorn
from functools import partial
import os
from PIL import Image
import io
import cv2
import numpy as np
import pandas as pd
import json
import requests
import pyperclip
import threading
import tkinter as tk
from tkinter import ttk
from PIL import ImageTk
import atexit
from sampletest import from_wraped_board
import queue

# ================= CONFIG =================
square_size = 64
board_side = square_size * 8
CSV_PATH = "pics_analysis_csv.csv"  # FIX 1: Added .csv extension
RAW_DIR = "raw_pics"
save_files=False
# canonical dataframe columns (keep consistent everywhere)
COLUMNS = ["image_name", "coords", "fen", "is_correct", "fen_corrected"]

# ============= INITIAL SETUP ==============
if not os.path.exists(RAW_DIR):
    os.makedirs(RAW_DIR)

def get_qr_code():
    try:
        # Get the IP address of this machine
        hostname = socket.gethostname()
        ip_address = socket.gethostbyname(hostname)

        # Build the URL (adjust port if needed)
        qr_data = f"http://{ip_address}:8000"

        # Generate QR code
        qr_img = qrcode.make(qr_data)

        # Resize for display
        qr_img = qr_img.resize((200, 200))
        qr_tk_img = ImageTk.PhotoImage(qr_img)

        return qr_tk_img

    except Exception as e:
        print(f"[ERROR] Creating QR code: {e}")
        return None

# shared objects
df_lock = threading.Lock()  # for thread safety between FastAPI thread and Tkinter (main) thread
df = pd.DataFrame(columns=COLUMNS)
next_image_num = 0

# Queue for notifying tkinter from FastAPI thread when a new record is appended
ui_queue = queue.Queue()

def load_df_on_start():
    """Only determine next_image_num from CSV; start with empty DataFrame."""
    global df, next_image_num

    
    print("[DBG] Does CSV exist?", os.path.exists(CSV_PATH))

    if os.path.exists(CSV_PATH):
        try:
            # Load only image_name column to minimize memory usage
            temp = pd.read_csv(CSV_PATH, usecols=["image_name"])
            print("[DBG] Read CSV image_name count:", len(temp))

            if len(temp) > 0:
                max_num = temp["image_name"].apply(lambda x: int(x) if str(x).isdigit() else -1).max()
                next_image_num = max_num + 1 if max_num >= 0 else len(temp)
            else:
                next_image_num = 0
        except Exception as e:
            print(f"[ERROR] Failed to read image_name column: {e}")
            next_image_num = 0
    else:
        next_image_num = 0

    # Start with empty DataFrame for current session
    with df_lock:
        df = pd.DataFrame(columns=COLUMNS)

    print(f"[INFO] Starting fresh session. next_image_num={next_image_num}")


# initial load
load_df_on_start()

# ============= FASTAPI APP ================
app = FastAPI()

# keep static mount as before (no behavior change)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.post("/")
async def upload_file(
    file: UploadFile = File(...),
    coords: str = Form(...),
    whose_move: str = Form(...),
    mode: str = Form(...)
):
    """
    Receives an uploaded image and relative coords (JSON string),
    saves raw image, warps board, generates FEN using from_wraped_board,
    optionally sends to puzzle server, copies FEN to clipboard, and
    appends entry to the shared dataframe.
    """
    global df,next_image_num
    
    
    
    # Read uploaded bytes and make PIL image
    contents = await file.read()
    
    img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
    
    
    # Save raw image immediately with numeric sequential name
    with df_lock:
        img_index = next_image_num
        # ensure we increment after we reserve this number
        next_image_num += 1
    
    if save_files:
        img_path = os.path.join(RAW_DIR, f"{img_index}.jpg")
        img_pil.save(img_path)
        print(f"[INFO] Saved image: {img_path}")
    
    
    # Parse coords
    coords_list = json.loads(coords)
    
    
    # Warp image (convert PIL->BGR numpy for warp function)
    warped = warp_image_by_relative_coords(
        cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR),
        coords_list
    )
    
    
    # Generate FEN
    
    fen_result = from_wraped_board(warped)
    
    if whose_move.lower().startswith("w"):
        fen_result += " w - - 0 1"
    else:
        fen_result += " b - - 0 1"
    
    # Puzzle mode behaviour preserved exactly
    if mode == "puzzle":
        url = "http://127.0.0.1:9756/add_puzzle"
        payload = {"fen": fen_result}
        try:
            response = requests.post(url, json=payload)
            status = response.status_code
        except Exception as e:
            status = str(e)
        
        # Note: when puzzle, original code returned here without appending to df or copying clipboard.
        
    
    # Copy to clipboard (preserve original behavior)
    try:
        pyperclip.copy(fen_result)
    except Exception:
        # Don't fail if clipboard not available; keep behavior similar to before
        print("[WARN] pyperclip.copy failed or not available.")
        pass
    
    # Append to DataFrame with expected column layout
    with df_lock:
        new_row = pd.DataFrame({
            "image_name": [str(img_index)],  # FIX 3: Store as string for consistency
            "coords": [json.dumps(coords_list)],
            "fen": [fen_result],
            "is_correct": [None],
            "fen_corrected": [None]
        })
        df = pd.concat([df, new_row], ignore_index=True)
        appended_index = len(df) - 1
    
    # Notify tkinter/main thread that a new row has been appended
    try:
        ui_queue.put_nowait({"type": "new_record", "index": appended_index})
    except Exception as e:
        # queue failure shouldn't break route; ignore
        print("[WARN] ui_queue.put failed:", e)
    
    if mode =="puzzle":
        return {"message": f"Puzzle mode sent - Status: {status}"}
    
    return {"message": "Copied to clipboard!", "fen": fen_result}

def warp_image_by_relative_coords(image, rel_coords):
    """
    Warps image to a square board based on relative coordinates.
    image → numpy array (BGR)
    rel_coords → list of dicts [{'x':..., 'y':...}, ...] or list of [x,y] pairs
    in order TL, TR, BR, BL
    """
    h, w = image.shape[:2]
    
    try:
        pts_src = np.array([
            [rel_coords[0]['x'] * w, rel_coords[0]['y'] * h],
            [rel_coords[1]['x'] * w, rel_coords[1]['y'] * h],
            [rel_coords[2]['x'] * w, rel_coords[2]['y'] * h],
            [rel_coords[3]['x'] * w, rel_coords[3]['y'] * h],
        ], dtype=np.float32)
    except Exception:
        pts_src = np.array([
            [rel_coords[0][0] * w, rel_coords[0][1] * h],
            [rel_coords[1][0] * w, rel_coords[1][1] * h],
            [rel_coords[2][0] * w, rel_coords[2][1] * h],
            [rel_coords[3][0] * w, rel_coords[3][1] * h],
        ], dtype=np.float32)
        
    
    pts_dst = np.array([
        [0, 0],
        [board_side - 1, 0],
        [board_side - 1, board_side - 1],
        [0, board_side - 1]
    ], dtype=np.float32)
    
    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(image, matrix, (board_side, board_side))
    
    return warped

# ============= TKINTER REVIEW UI =============
current_index = [0]
welcome_shown = [True]  # visible only until first record exists

def save_df_to_csv():
    """Merge current session DataFrame with existing CSV on disk."""
    if not save_files:
        print("Not saving anything in csv")
        return
    with df_lock:
        if len(df) == 0:
            print("[INFO] No new data to save.")
            return

        # Try to load existing CSV
        if os.path.exists(CSV_PATH):
            try:
                old_df = pd.read_csv(CSV_PATH)
                # Ensure consistent columns
                for col in COLUMNS:
                    if col not in old_df.columns:
                        old_df[col] = None
                old_df = old_df.reindex(columns=COLUMNS)
            except Exception as e:
                print(f"[WARN] Could not load existing CSV, starting new: {e}")
                old_df = pd.DataFrame(columns=COLUMNS)
        else:
            old_df = pd.DataFrame(columns=COLUMNS)

        # Merge
        combined_df = pd.concat([old_df, df], ignore_index=True)

        # Save
        combined_df.to_csv(CSV_PATH, index=False)
        print(f"[INFO] Saved {len(df)} new rows (total {len(combined_df)} rows) to {CSV_PATH}")


def start_tkinter_ui():
    """
    Replacement start_tkinter_ui() — displays photo + editable PNG-based chessboard,
    piece palette with click & drag-to-place, flip/reset, and saving corrected FEN.
    Relies on module-level: tk, Image, ImageTk, os, df, df_lock, RAW_DIR, ui_queue,
    current_index, welcome_shown, save_df_to_csv, square_size, board_side
    """
    root = tk.Tk()
    root.title("FEN Browser")
    root.configure(bg="#2C2F33")
    root.geometry("1200x820")

    def send_corrected_fen_to_server(fen:str):
        r = requests.post("http://127.0.0.1:9756/add_puzzle", json={"fen": fen})

    # ---------- CONFIG (use module-level square_size/board_side) ----------
    PIECE_FOLDER = "chess.com pieces"
    local_square = square_size
    local_board_side = board_side

    # ---------- STATE ----------
    # matrix[r][c] stores piece key like "wp", "bn" or None; row 0 = top (rank 8 in FEN)
    matrix = [[None for _ in range(8)] for _ in range(8)]
    active_piece = None         # selected piece for click placement
    dragging_piece = None       # piece currently being dragged (None = eraser)
    drag_image_id = None        # canvas id of the drag ghost
    board_flipped = False       # if True: display rotated
    pawn_direction_flipped = False # new state variable

    # ---------- LOAD PIECE IMAGES ----------
    def load_piece_images():
        pieces = {}
        # try to load all expected files; keep PhotoImage for Tk display
        for color in ["w", "b"]:
            for piece in ["p", "n", "b", "r", "q", "k"]:
                key = f"{color}{piece}"
                fname = f"{key}.png"
                path = os.path.join(PIECE_FOLDER, fname)
                if os.path.exists(path):
                    try:
                        pil = Image.open(path).convert("RGBA").resize((local_square, local_square), Image.LANCZOS)
                        pieces[key] = ImageTk.PhotoImage(pil)
                    except Exception as e:
                        print("[WARN] Could not load piece", path, ":", e)
        return pieces

    piece_images = load_piece_images()

    # eraser placeholder (draw a simple X if no eraser asset)
    def make_eraser_image():
        pil = Image.new("RGBA", (local_square, local_square), (0, 0, 0, 0))
        draw = Image.new("RGBA", (local_square, local_square), (0, 0, 0, 0))
        # draw a simple gray X
        from PIL import ImageDraw
        d = ImageDraw.Draw(pil)
        d.line((6, 6, local_square - 6, local_square - 6), fill=(200, 200, 200, 255), width=3)
        d.line((6, local_square - 6, local_square - 6, 6), fill=(200, 200, 200, 255), width=3)
        return ImageTk.PhotoImage(pil)

    eraser_img = make_eraser_image()

    # keep refs so GC doesn't drop them
    _keep_images = list(piece_images.values()) + [eraser_img]

    # ---------- FEN <-> MATRIX helpers ----------
    def parse_fen_to_matrix(fen):
        # Returns matrix (8 rows, each 8 columns) from FEN placement (rank8 -> rank1)
        try:
            placement = fen.split()[0]
        except Exception:
            placement = "8/8/8/8/8/8/8/8"
        rows = placement.split("/")
        mat = []
        for row_str in rows:
            row = []
            for ch in row_str:
                if ch.isdigit():
                    row.extend([None] * int(ch))
                else:
                    color = "w" if ch.isupper() else "b"
                    row.append(f"{color}{ch.lower()}")
            # pad/truncate to 8
            if len(row) < 8:
                row.extend([None] * (8 - len(row)))
            mat.append(row[:8])
        while len(mat) < 8:
            mat.append([None] * 8)
        return mat

    def matrix_to_fen(mat):
        # Build piece placement FEN (no castling etc), then append a minimal suffix
        fen_rows = []
        for row in mat:
            s = ""
            empty = 0
            for cell in row:
                if cell is None:
                    empty += 1
                else:
                    if empty:
                        s += str(empty)
                        empty = 0
                    color, piece = cell[0], cell[1]
                    s += piece.upper() if color == "w" else piece.lower()
            if empty:
                s += str(empty)
            fen_rows.append(s)
        return "/".join(fen_rows) + " w - - 0 1"

    # helper: original generated FEN for current record (for Reset)
    def original_generated_fen():
        with df_lock:
            if len(df) == 0:
                return "8/8/8/8/8/8/8/8 w - - 0 1"
            idx = current_index[0]
            row = df.iloc[idx].to_dict()
            return row.get("fen") or "8/8/8/8/8/8/8/8 w - - 0 1"

    # New function to draw pawn direction arrows
    def draw_pawn_direction(dr, dc, piece_type):
        cx = dc * local_square + local_square / 2
        cy = dr * local_square + local_square / 2
        
        arrow_size = 8
        arrow_color = "#99AAB5"
        
        # Default direction (white up, black down)
        if piece_type == "wp":
            if not pawn_direction_flipped:
                # White pawn points up
                board_canvas.create_polygon(
                    cx, cy - arrow_size,
                    cx - arrow_size, cy,
                    cx + arrow_size, cy,
                    fill=arrow_color, tags=("pawn_dir",)
                )
            else:
                # Flipped white pawn points down
                board_canvas.create_polygon(
                    cx, cy + arrow_size,
                    cx - arrow_size, cy,
                    cx + arrow_size, cy,
                    fill=arrow_color, tags=("pawn_dir",)
                )
        elif piece_type == "bp":
            if not pawn_direction_flipped:
                # Black pawn points down
                board_canvas.create_polygon(
                    cx, cy + arrow_size,
                    cx - arrow_size, cy,
                    cx + arrow_size, cy,
                    fill=arrow_color, tags=("pawn_dir",)
                )
            else:
                # Flipped black pawn points up
                board_canvas.create_polygon(
                    cx, cy - arrow_size,
                    cx - arrow_size, cy,
                    cx + arrow_size, cy,
                    fill=arrow_color, tags=("pawn_dir",)
                )

    # ---------- DRAW BOARD & PIECES ----------
    def draw_board_from_matrix(mat):
        # redraw whole canvas (squares + pieces)
        board_canvas.delete("all")
        light_color = "#EEEED2"
        dark_color = "#769656"
        # draw squares
        for dr in range(8):
            for dc in range(8):
                x1 = dc * local_square
                y1 = dr * local_square
                x2 = x1 + local_square
                y2 = y1 + local_square
                fill = light_color if (dr + dc) % 2 == 0 else dark_color
                board_canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="")

        # draw pieces (matrix index -> display mapping depends on flip)
        for dr in range(8):
            for dc in range(8):
                if not board_flipped:
                    mr, mc = dr, dc
                else:
                    mr, mc = 7 - dr, 7 - dc
                piece = mat[mr][mc]
                if piece and piece in piece_images:
                    # center the piece in square
                    cx = dc * local_square + local_square / 2
                    cy = dr * local_square + local_square / 2
                    board_canvas.create_image(cx, cy, image=piece_images[piece], anchor="center", tags=("piece", f"p_{mr}_{mc}"))
                    
                    # Draw pawn direction if it's a pawn
                    if 'p' in piece:
                        draw_pawn_direction(dr, dc, piece)

        # optionally draw coordinates along edges (small, subtle)
        coord_color = "#99AAB5"
        font_small = ("Segoe UI", 8)
        for i in range(8):
            # file letters at bottom/ top depending on flip
            letter = chr(ord('a') + i)
            if not board_flipped:
                # show files at bottom
                board_canvas.create_text(i * local_square + local_square/2, local_board_side + 10, text=letter, fill=coord_color, font=font_small)
                # show ranks on left
                rank = str(8 - i)
                board_canvas.create_text(-10, i * local_square + local_square/2, text=rank, fill=coord_color, font=font_small)
            else:
                letterf = chr(ord('a') + (7 - i))
                board_canvas.create_text(i * local_square + local_square/2, local_board_side + 10, text=letterf, fill=coord_color, font=font_small)
                rank = str(i + 1)
                board_canvas.create_text(-10, i * local_square + local_square/2, text=rank, fill=coord_color, font=font_small)

    # ---------- BOARD CLICK (place using selected active_piece) ----------
    def on_board_click(event):
        nonlocal matrix, active_piece
        dc = int(event.x // local_square)
        dr = int(event.y // local_square)
        if 0 <= dr < 8 and 0 <= dc < 8:
            if not board_flipped:
                mr, mc = dr, dc
            else:
                mr, mc = 7 - dr, 7 - dc

            # if active_piece is None -> eraser
            matrix[mr][mc] = active_piece
            is_correct_var.set("False")
            on_correctness_change()
            draw_board_from_matrix(matrix)
            # update corrected entry
            corrected_entry.delete(0, tk.END)
            corrected_entry.insert(0, matrix_to_fen(matrix))

    # ---------- PALETTE CLICK / DRAG HANDLERS ----------
    def select_palette_piece(pk):
        # set active_piece (pk can be None for eraser)
        nonlocal active_piece
        active_piece = pk
        # visual feedback
        for k, btn in piece_buttons.items():
            if k == pk:
                btn.config(relief="sunken", bd=2)
            else:
                btn.config(relief="flat", bd=0)

    def start_drag_from_palette(event, pk):
        """Begin dragging a piece from palette. Creates a ghost image on board_canvas and binds motion & release."""
        nonlocal dragging_piece, drag_image_id
        dragging_piece = pk  # can be None for eraser
        # compute initial canvas coords
        cx = event.x_root - board_canvas.winfo_rootx()
        cy = event.y_root - board_canvas.winfo_rooty()
        # create ghost image (use piece image or eraser)
        img = piece_images.get(pk) if pk in piece_images else eraser_img
        # clamp coords to inside canvas (so create_image doesn't error)
        # create image at center
        drag_image_id = board_canvas.create_image(cx, cy, image=img, anchor="center", tags=("drag",))
        # bind motion and release on root
        root.bind("<Motion>", update_drag)
        root.bind("<ButtonRelease-1>", end_drag)

    def update_drag(event):
        """Move drag ghost to follow cursor."""
        nonlocal drag_image_id
        if drag_image_id is None:
            return
        cx = event.x_root - board_canvas.winfo_rootx()
        cy = event.y_root - board_canvas.winfo_rooty()
        # move ghost
        board_canvas.coords(drag_image_id, cx, cy)

    def end_drag(event):
        """Finish drag-and-drop: place piece if over board, otherwise just select it."""
        nonlocal dragging_piece, drag_image_id, active_piece, matrix

        # Compute drop location relative to board
        cx = event.x_root - board_canvas.winfo_rootx()
        cy = event.y_root - board_canvas.winfo_rooty()
        placed_on_board = (0 <= cx < local_board_side and 0 <= cy < local_board_side)

        if placed_on_board:
            # Convert drop coordinates to matrix indices
            dc = int(cx // local_square)
            dr = int(cy // local_square)
            if not board_flipped:
                mr, mc = dr, dc
            else:
                mr, mc = 7 - dr, 7 - dc

            # Apply the placement (None means erase)
            matrix[mr][mc] = dragging_piece
            draw_board_from_matrix(matrix)

            # Update corrected FEN entry
            corrected_entry.delete(0, tk.END)
            corrected_entry.insert(0, matrix_to_fen(matrix))

            # Auto-mark as Incorrect in UI
            is_correct_var.set("False")
            on_correctness_change()

            # Keep placed piece as the active one for further clicks
            active_piece = dragging_piece
            select_palette_piece(active_piece)

        else:
            # Dropped outside board: just select the piece in palette
            active_piece = dragging_piece
            select_palette_piece(active_piece)

        # Clean up drag ghost
        if drag_image_id:
            try:
                board_canvas.delete(drag_image_id)
            except Exception:
                pass
        drag_image_id = None
        dragging_piece = None

        # Unbind drag events
        try:
            root.unbind("<Motion>")
            root.unbind("<ButtonRelease-1>")
        except Exception:
            pass

    # ---------- FLIP / RESET helpers ----------
    def toggle_flip():
        nonlocal board_flipped
        board_flipped = not board_flipped
        draw_board_from_matrix(matrix)
    
    # New function to toggle pawn direction
    def toggle_pawn_direction():
        nonlocal pawn_direction_flipped
        pawn_direction_flipped = not pawn_direction_flipped
        draw_board_from_matrix(matrix)

    def reset_to_generated():
        nonlocal matrix, pawn_direction_flipped
        fen = original_generated_fen()
        matrix = parse_fen_to_matrix(fen)
        draw_board_from_matrix(matrix)
        corrected_entry.delete(0, tk.END)
        corrected_entry.insert(0, matrix_to_fen(matrix))
        select_palette_piece(None)
        # Reset pawn direction on full reset
        pawn_direction_flipped = False


    # ---------- UI BUILD ----------
    # header
    lbl_image_name = tk.Label(root, text="", font=("Segoe UI", 16, "bold"), fg="white", bg="#2C2F33")
    lbl_image_name.pack(pady=8)

    # boards area (left: photo, right: board)
    boards_frame = tk.Frame(root, bg="#2C2F33")
    boards_frame.pack(pady=6)

    img_label = tk.Label(boards_frame, bg="#2C2F33")
    img_label.grid(row=0, column=0, padx=12)

    board_canvas = tk.Canvas(boards_frame, width=local_board_side, height=local_board_side, bg="#2C2F33", highlightthickness=0)
    board_canvas.grid(row=0, column=1, padx=12)
    board_canvas.bind("<Button-1>", on_board_click)

    # FEN display
    lbl_fen = tk.Label(root, text="", wraplength=900, font=("Consolas", 11), fg="#99AAB5", bg="#2C2F33", justify="left")
    lbl_fen.pack(pady=6)

    # palette frame
    palette_frame = tk.Frame(root, bg="#2C2F33")
    palette_frame.pack(pady=8)

    palette_keys = ["wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk", None]
    piece_buttons = {}
    for pk in palette_keys:
        if pk is None:
            # eraser button
            w = tk.Label(palette_frame, image=eraser_img, bg="#2C2F33", bd=0, relief="flat")
            w.image = eraser_img
        else:
            img = piece_images.get(pk)
            if img is not None:
                w = tk.Label(palette_frame, image=img, bg="#2C2F33", bd=0, relief="flat")
                w.image = img
            else:
                w = tk.Label(palette_frame, text=pk, bg="#2C2F33", fg="white", bd=0, relief="flat", padx=6, pady=6)
        # click selects
        w.bind("<Button-1>", lambda e, k=pk: select_palette_piece(k))
        # press initiates drag
        w.bind("<ButtonPress-1>", lambda e, k=pk: start_drag_from_palette(e, k))
        w.pack(side="left", padx=4)
        piece_buttons[pk] = w

    # ---------- Controls below ----------
    controls_frame = tk.Frame(root, bg="#2C2F33")
    controls_frame.pack(pady=6)

    is_correct_var = tk.StringVar(value="")
    corrected_entry = tk.Entry(root, width=90, font=("Segoe UI", 10))

    def apply_changes():
        with df_lock:
            if len(df) == 0:
                return
            idx = current_index[0]
            v = is_correct_var.get()
            if v == "True":
                df.at[idx, "is_correct"] = True
                df.at[idx, "fen_corrected"] = None
            elif v == "False":
                df.at[idx, "is_correct"] = False
                val = corrected_entry.get().strip()
                df.at[idx, "fen_corrected"] = val if val else None
            else:
                df.at[idx, "is_correct"] = None
                df.at[idx, "fen_corrected"] = None
        status_lbl.config(text="Saved changes to DataFrame")

    def save_correction_now():
        with df_lock:
            if len(df) == 0:
                return
            idx = current_index[0]
            val = corrected_entry.get().strip()
            if val:
                df.at[idx, "fen_corrected"] = val
                df.at[idx, "is_correct"] = False
        status_lbl.config(text="Saved correction to DataFrame")

    def on_correctness_change():
        if is_correct_var.get() == "False":
            corrected_entry.pack(pady=6)
        else:
            corrected_entry.pack_forget()

    style_btn = {"font": ("Segoe UI", 10), "bg": "lightgray", "fg": "black", "relief": "flat", "width": 14, "height": 1,"activeforeground":"white","activebackground":"gray"}

    tk.Radiobutton(controls_frame, text="Correct", variable=is_correct_var, value="True",
                   command=on_correctness_change, bg="#2C2F33", fg="white", selectcolor="#7289DA").grid(row=0, column=0, padx=6)
    tk.Radiobutton(controls_frame, text="Incorrect", variable=is_correct_var, value="False",
                   command=on_correctness_change, bg="#2C2F33", fg="white", selectcolor="#7289DA").grid(row=0, column=1, padx=6)
    tk.Radiobutton(controls_frame, text="Unknown / Skip", variable=is_correct_var, value="",
                   command=on_correctness_change, bg="#2C2F33", fg="white", selectcolor="#7289DA").grid(row=0, column=2, padx=6)

    btn_modify = tk.Button(root, text="Modify DF", command=apply_changes, **style_btn)
    btn_modify.pack(pady=6)

    misc_frame = tk.Frame(root, bg="#2C2F33")
    misc_frame.pack(pady=4)
    btn_save_corr = tk.Button(misc_frame, text="Save Correction Now", command=save_correction_now, **style_btn)
    btn_save_corr.grid(row=0, column=0, padx=6)
    btn_reset = tk.Button(misc_frame, text="Reset to Generated", command=reset_to_generated, **style_btn)
    btn_reset.grid(row=0, column=1, padx=6)
    btn_flip = tk.Button(misc_frame, text="Flip Board", command=toggle_flip, **style_btn)
    btn_flip.grid(row=0, column=2, padx=6)
    # New button for flipping pawn directions
    btn_pawn_dir_flip = tk.Button(misc_frame, text="Flip Pawn Direction", command=toggle_pawn_direction, **style_btn)
    btn_pawn_dir_flip.grid(row=0, column=3, padx=6)
    btn_send_to_server = tk.Button(
    misc_frame,
    text="Connect Server",
    command=lambda:send_corrected_fen_to_server(corrected_entry.get().strip()),
    **style_btn
)
    btn_send_to_server.grid(row=0, column=4, padx=6)

    # ---------- Navigation ----------
    nav_frame = tk.Frame(root, bg="#2C2F33")
    nav_frame.pack(pady=8)

    def navigate(direction):
        apply_changes()
        with df_lock:
            if len(df) == 0:
                return
            
            new_idx = max(0, min(len(df) - 1, current_index[0] + direction))
        load_entry(new_idx)

    def go_latest():
        with df_lock:
            if len(df) == 0:
                return
            apply_changes()
            new_idx = len(df) - 1
        load_entry(new_idx)

    btn_prev = tk.Button(nav_frame, text="<< Back", command=lambda: navigate(-1), **style_btn)
    btn_prev.grid(row=0, column=0, padx=6)
    btn_latest = tk.Button(nav_frame, text="Latest FEN", command=lambda: go_latest(), **style_btn)
    btn_latest.grid(row=0, column=1, padx=6)
    btn_next = tk.Button(nav_frame, text="Next >>", command=lambda: navigate(1), **style_btn)
    btn_next.grid(row=0, column=2, padx=6)

    status_lbl = tk.Label(root, text="", font=("Segoe UI", 10), fg="#99AAB5", bg="#2C2F33")
    status_lbl.pack(pady=6)

    img_label._photo = None

    # ---------- Entry loading ----------
    def load_entry(index):
        nonlocal matrix, active_piece, pawn_direction_flipped
        with df_lock:
            if len(df) == 0:
                show_welcome()
                return
            idx = max(0, min(len(df) - 1, index))
            row = df.iloc[idx].to_dict()

        lbl_image_name.config(text=f"Image: {row['image_name']}")
        lbl_fen.config(text=f"Generated FEN: {row['fen']}")

        # Show original photo
        img_path = os.path.join(RAW_DIR, f"{row['image_name']}.jpg")
        if os.path.exists(img_path):
            try:
                pil_img = Image.open(img_path)
                pil_img.thumbnail((480, 480))
                tk_img = ImageTk.PhotoImage(pil_img)
                img_label.config(image=tk_img)
                img_label._photo = tk_img
            except Exception as e:
                print(f"[ERROR] Loading image: {e}")
                img_label.config(image="", text="(Error loading image)")
                img_label._photo = None
        else:
            img_label.config(image="", text="(No image file)")
            img_label._photo = None

        # Correctness radio
        if row.get("is_correct") is None or (isinstance(row.get("is_correct"), float) and np.isnan(row["is_correct"])):
            is_correct_var.set("")
        else:
            is_correct_var.set(str(bool(row["is_correct"])))

        # Decide which FEN to show & use for board
        fc = row.get("fen_corrected", None)
        if isinstance(fc, float) and np.isnan(fc):
            fc = None
        fen_to_use = fc if fc else row.get("fen", "")

        corrected_entry.delete(0, tk.END)
        corrected_entry.insert(0, fen_to_use)

        on_correctness_change()

        current_index[0] = idx
        hide_welcome()
        
        # Reset pawn direction state whenever a new entry is loaded
        pawn_direction_flipped = False

        with df_lock:
            status_lbl.config(text=f"Record {idx+1} / {len(df)}")

        # Initialize editable matrix from chosen FEN and draw
        if fen_to_use:
            matrix = parse_fen_to_matrix(fen_to_use)
            draw_board_from_matrix(matrix)
            select_palette_piece(None)

    def show_welcome():
        lbl_image_name.config(text="Welcome to the FEN Browser!")

        qr_tk_img = get_qr_code()
        if qr_tk_img:
            img_label.config(image=qr_tk_img, text="")
            img_label._photo = qr_tk_img
        else:
            img_label.config(image="", text="(QR code unavailable)")
            img_label._photo = None

        lbl_fen.config(text="Waiting for first record...")
        corrected_entry.delete(0, tk.END)
        is_correct_var.set("")
        status_lbl.config(text="")
        welcome_shown[0] = True


    def hide_welcome():
        welcome_shown[0] = False

    def periodic_refresh():
        with df_lock:
            current_len = len(df)

        if welcome_shown[0] and current_len > 0:
            load_entry(0)

        try:
            while True:
                msg = ui_queue.get_nowait()
                if isinstance(msg, dict) and msg.get("type") == "new_record":
                    idx = int(msg.get("index", current_len - 1))
                    load_entry(idx)
        except queue.Empty:
            pass
        except Exception as e:
            print("[WARN] periodic_refresh queue handling error:", e)

        root.after(300, periodic_refresh)

    def on_close():
        #save_df_to_csv()
        apply_changes()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    # start with first record or welcome
    with df_lock:
        if len(df) > 0:
            load_entry(0)
        else:
            show_welcome()

    periodic_refresh()
    root.mainloop()


# ============ SAVE ON EXIT ============
@atexit.register
def save_csv():
    # attempt to save at process exit as well
    try:
        
        save_df_to_csv()
    except Exception as e:
        print("[WARN] error saving CSV at exit:", e)

# ============ STARTUP: run API in background thread, Tkinter in main thread ============
def run_api():
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    # start FastAPI in a daemon thread (same process, so queue works)
    threading.Thread(target=run_api, daemon=True).start()
    # run Tkinter UI on main thread (macOS requirement)
    start_tkinter_ui()
