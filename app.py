import socket
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.staticfiles import StaticFiles
import qrcode
import uvicorn
from functools import partial
import os
from PIL import Image, ImageDraw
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
import datetime

# ================= CONFIG =================
square_size = 64
board_side = square_size * 8
CSV_PATH = "pics_analysis_csv.csv" # FIX: Corrected filename
RAW_DIR = "raw_pics"
save_files=True # Set to True to enable saving images and CSV

# FIX 1: Added new columns for timestamp, user_color, and game_type
# Canonical dataframe columns (keep consistent everywhere)
COLUMNS = ["timestamp", "image_name", "user_color", "game_type", "coords", "fen", "is_correct", "fen_corrected"]


# ============= INITIAL SETUP ==============
if not os.path.exists(RAW_DIR):
    os.makedirs(RAW_DIR)

def get_qr_code():
    """Generates a QR code for the server's local IP address."""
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
    """Determines the next image number from the existing CSV on startup."""
    global df, next_image_num

    print("[DBG] Does CSV exist?", os.path.exists(CSV_PATH))

    if os.path.exists(CSV_PATH):
        try:
            # Load only image_name column to determine the next number
            temp_df = pd.read_csv(CSV_PATH, usecols=["image_name"], converters={'image_name': str})
            print("[DBG] Read CSV image_name count:", len(temp_df))

            if not temp_df.empty:
                # Find the maximum numeric image name and add 1
                max_num = temp_df["image_name"].apply(lambda x: int(x) if x.isdigit() else -1).max()
                next_image_num = max_num + 1
            else:
                next_image_num = 0
        except Exception as e:
            print(f"[ERROR] Failed to read image_name column from CSV: {e}")
            next_image_num = 0
    else:
        next_image_num = 0

    # Start with an empty DataFrame for the current session
    with df_lock:
        df = pd.DataFrame(columns=COLUMNS)

    print(f"[INFO] Starting fresh session. next_image_num={next_image_num}")


# Initial load on startup
load_df_on_start()

# ============= FASTAPI APP ================
app = FastAPI()

if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.post("/")
async def upload_file(
    file: UploadFile = File(...),
    coords: str = Form(...),
    whose_move: str = Form(...),
    mode: str = Form(...),
    user_color: str = Form(...) # FIX 2: Added user_color form field
):
    """
    Receives an uploaded image, metadata, and user's chosen color.
    Processes the image, generates FEN, and appends a new record to the shared DataFrame.
    """
    global df, next_image_num

    contents = await file.read()
    img_pil = Image.open(io.BytesIO(contents)).convert("RGB")

    # Reserve the next image number atomically
    with df_lock:
        img_index = next_image_num
        next_image_num += 1

    if save_files:
        img_path = os.path.join(RAW_DIR, f"{img_index}.jpg")
        img_pil.save(img_path)
        print(f"[INFO] Saved image: {img_path}")

    # Parse coordinates
    coords_list = json.loads(coords)

    # Warp image to a standard chessboard
    warped = warp_image_by_relative_coords(
        cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR),
        coords_list
    )

    # Generate FEN from the warped board image
    fen_result = from_wraped_board(warped)
    fen=fen_result
    fen_result += f" {whose_move[0].lower()} - - 0 1"
    

    # Handle puzzle mode separately
    if mode == "puzzle":
        url = "http://127.0.0.1:9756/add_puzzle"
        payload = {"fen": fen_result}

        try:
            response = requests.post(url, json=payload)
            status = response.status_code
        except Exception as e:
            status = str(e)
        # In puzzle mode, we don't add to the review UI/DataFrame
        #return {"message": f"Puzzle mode sent - Status: {status}"}
    else:
        if user_color[0].lower() =="b":
            fen_result = "/".join(reversed(fen.split("/"))) + f" {whose_move[0].lower()} - - 0 1"
            cheat_color="w"
        else:
            cheat_color="b"
        url = "http://127.0.0.1:5677/new-game"

        payload = {
            "fen": fen_result,
            "play_as": cheat_color
        }

        response = requests.post(url, json=payload)

    # Copy FEN to clipboard
    try:
        pyperclip.copy(fen_result)
    except Exception:
        print("[WARN] pyperclip.copy failed or not available.")
        pass

    # Append the new record to the DataFrame
    with df_lock:
        # FIX 3: Create a new row with all the required columns
        new_row = pd.DataFrame({
            "timestamp": [datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            "image_name": [str(img_index)],
            "user_color": [user_color],
            "game_type": [mode],
            "coords": [json.dumps(coords_list)],
            "fen": [fen_result],
            "is_correct": [None],
            "fen_corrected": [None]
        }, columns=COLUMNS)

        df = pd.concat([df, new_row], ignore_index=True)
        appended_index = len(df) - 1

    # Notify the Tkinter UI that a new record is available
    try:
        ui_queue.put_nowait({"type": "new_record", "index": appended_index})
    except Exception as e:
        print("[WARN] ui_queue.put failed:", e)

    return {"message": "Copied to clipboard!", "fen": fen_result}

def warp_image_by_relative_coords(image, rel_coords):
    """Warps an image to a square board based on relative corner coordinates."""
    h, w = image.shape[:2]
    
    # Handle both dict and list formats for coordinates
    try:
        pts_src = np.array([
            [rel_coords[0][0] * w, rel_coords[0][1] * h],
            [rel_coords[1][0] * w, rel_coords[1][1] * h],
            [rel_coords[2][0] * w, rel_coords[2][1] * h],
            [rel_coords[3][0] * w, rel_coords[3][1] * h],
        ], dtype=np.float32)
        
    except (TypeError, KeyError):
        pts_src = np.array([
            [rel_coords[0]['x'] * w, rel_coords[0]['y'] * h],
            [rel_coords[1]['x'] * w, rel_coords[1]['y'] * h],
            [rel_coords[2]['x'] * w, rel_coords[2]['y'] * h],
            [rel_coords[3]['x'] * w, rel_coords[3]['y'] * h],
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
welcome_shown = [True]

def save_df_to_csv():
    """Merges the current session's DataFrame with the existing CSV on disk."""
    if not save_files:
        print("[INFO] File saving is disabled. Not writing to CSV.")
        return
        
    with df_lock:
        if df.empty:
            print("[INFO] No new data in this session to save.")
            return

        # Make a copy to work with
        session_df = df.copy()

    # Set image_name as the index for merging
    session_df.set_index('image_name', inplace=True)

    try:
        if os.path.exists(CSV_PATH):
            # Load existing data, also using image_name as index
            old_df = pd.read_csv(CSV_PATH, converters={'image_name': str})
            old_df.set_index('image_name', inplace=True)
            
            # Update existing rows and append new ones
            combined_df = old_df.copy()
            combined_df.update(session_df)
            
            # Find new rows in session_df that are not in old_df
            new_rows = session_df[~session_df.index.isin(old_df.index)]
            combined_df = pd.concat([combined_df, new_rows])
        else:
            # If no old CSV, the combined is just the session data
            combined_df = session_df

        # Sort by numeric value of index (image_name) before saving
        combined_df.index = pd.to_numeric(combined_df.index)
        combined_df.sort_index(inplace=True)
        combined_df.index = combined_df.index.astype(str)

        # Save the merged result
        combined_df.reset_index(inplace=True)
        combined_df.to_csv(CSV_PATH, index=False, columns=COLUMNS)
        print(f"[INFO] Saved/updated {len(session_df)} records to {CSV_PATH}. Total rows: {len(combined_df)}")

    except Exception as e:
        print(f"[ERROR] Failed to save DataFrame to CSV: {e}")


def start_tkinter_ui():
    """Initializes and runs the main Tkinter review application."""
    root = tk.Tk()
    root.title("FEN Browser")
    root.configure(bg="#2C2F33")
    root.geometry("1200x820")

    def send_corrected_fen_to_server(fen:str,server=1,get_player="w"):
        if not fen:
            print("[WARN] Corrected FEN is empty, not sending.")
            return
        if server==2:
            url = "http://127.0.0.1:5677/new-game"

            payload = {
                "fen": fen,
                "play_as": get_player
            }

            requests.post(url, json=payload)
            print(f"[INFO] Sent corrected FEN to server")
            return
            
        r = requests.post("http://127.0.0.1:9756/add_puzzle", json={"fen": fen})
        print(f"[INFO] Sent corrected FEN to server, status: {r.status_code}")


    # ---------- CONFIG ----------
    PIECE_FOLDER = "chess.com pieces"
    local_square = square_size
    local_board_side = board_side

    # ---------- STATE ----------
    matrix = [[None for _ in range(8)] for _ in range(8)]
    active_piece = None
    dragging_piece = None
    drag_image_id = None
    board_flipped = False
    pawn_direction_flipped = False

    # ---------- LOAD PIECE IMAGES ----------
    def load_piece_images():
        pieces = {}
        for color in ["w", "b"]:
            for piece in ["p", "n", "b", "r", "q", "k"]:
                key = f"{color}{piece}"
                path = os.path.join(PIECE_FOLDER, f"{key}.png")
                if os.path.exists(path):
                    try:
                        pil = Image.open(path).convert("RGBA").resize((local_square, local_square), Image.LANCZOS)
                        pieces[key] = ImageTk.PhotoImage(pil)
                    except Exception as e:
                        print(f"[WARN] Could not load piece {path}: {e}")
        return pieces

    piece_images = load_piece_images()

    def make_eraser_image():
        pil = Image.new("RGBA", (local_square, local_square), (0, 0, 0, 0))
        d = ImageDraw.Draw(pil)
        d.line((6, 6, local_square - 6, local_square - 6), fill=(200, 200, 200, 255), width=3)
        d.line((6, local_square - 6, local_square - 6, 6), fill=(200, 200, 200, 255), width=3)
        return ImageTk.PhotoImage(pil)

    eraser_img = make_eraser_image()
    _keep_images = list(piece_images.values()) + [eraser_img]

    # ---------- FEN <-> MATRIX helpers ----------
    def parse_fen_to_matrix(fen):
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
            mat.append(row)
        return mat

    def matrix_to_fen(mat):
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

    def original_generated_fen():
        with df_lock:
            if df.empty: return "8/8/8/8/8/8/8/8 w - - 0 1"
            row = df.iloc[current_index[0]].to_dict()
            return row.get("fen") or "8/8/8/8/8/8/8/8 w - - 0 1"

    def draw_pawn_direction(dr, dc, piece_type):
        cx = dc * local_square + local_square / 2
        cy = dr * local_square + local_square / 2
        arrow_size = 8
        arrow_color = "#99AAB5"
        
        if piece_type == "wp":
            direction = -1 if not pawn_direction_flipped else 1
            board_canvas.create_polygon(cx, cy + direction * arrow_size, cx - arrow_size, cy, cx + arrow_size, cy, fill=arrow_color, tags=("pawn_dir",))
        elif piece_type == "bp":
            direction = 1 if not pawn_direction_flipped else -1
            board_canvas.create_polygon(cx, cy + direction * arrow_size, cx - arrow_size, cy, cx + arrow_size, cy, fill=arrow_color, tags=("pawn_dir",))

    # ---------- DRAW BOARD & PIECES ----------
    def draw_board_from_matrix(mat):
        board_canvas.delete("all")
        light_color, dark_color = "#EEEED2", "#769656"
        for dr in range(8):
            for dc in range(8):
                x1, y1 = dc * local_square, dr * local_square
                board_canvas.create_rectangle(x1, y1, x1 + local_square, y1 + local_square, fill=light_color if (dr + dc) % 2 == 0 else dark_color, outline="")

        for dr in range(8):
            for dc in range(8):
                mr, mc = (7 - dr, 7 - dc) if board_flipped else (dr, dc)
                if 0 <= mr < 8 and 0 <= mc < 8:
                    piece = mat[mr][mc]
                    if piece and piece in piece_images:
                        cx, cy = dc * local_square + local_square / 2, dr * local_square + local_square / 2
                        board_canvas.create_image(cx, cy, image=piece_images[piece], anchor="center", tags=("piece",))
                        if 'p' in piece:
                            draw_pawn_direction(dr, dc, piece)

    # ---------- BOARD & PALETTE EVENT HANDLERS ----------
    def on_board_click(event):
        nonlocal matrix
        dc, dr = int(event.x // local_square), int(event.y // local_square)
        if 0 <= dr < 8 and 0 <= dc < 8:
            mr, mc = (7 - dr, 7 - dc) if board_flipped else (dr, dc)
            matrix[mr][mc] = active_piece
            is_correct_var.set("False")
            on_correctness_change()
            draw_board_from_matrix(matrix)
            corrected_entry.delete(0, tk.END)
            corrected_entry.insert(0, matrix_to_fen(matrix))

    def select_palette_piece(pk):
        nonlocal active_piece
        active_piece = pk
        for k, btn in piece_buttons.items():
            btn.config(relief="sunken" if k == pk else "flat", bd=2 if k == pk else 0)

    def start_drag_from_palette(event, pk):
        nonlocal dragging_piece, drag_image_id
        dragging_piece = pk
        cx, cy = event.x_root - board_canvas.winfo_rootx(), event.y_root - board_canvas.winfo_rooty()
        img = piece_images.get(pk, eraser_img)
        drag_image_id = board_canvas.create_image(cx, cy, image=img, anchor="center", tags=("drag",))
        root.bind("<Motion>", update_drag)
        root.bind("<ButtonRelease-1>", end_drag)

    def update_drag(event):
        if drag_image_id:
            cx, cy = event.x_root - board_canvas.winfo_rootx(), event.y_root - board_canvas.winfo_rooty()
            board_canvas.coords(drag_image_id, cx, cy)

    def end_drag(event):
        nonlocal dragging_piece, drag_image_id, active_piece, matrix
        cx, cy = event.x_root - board_canvas.winfo_rootx(), event.y_root - board_canvas.winfo_rooty()
        
        if 0 <= cx < local_board_side and 0 <= cy < local_board_side:
            dc, dr = int(cx // local_square), int(cy // local_square)
            mr, mc = (7 - dr, 7 - dc) if board_flipped else (dr, dc)
            matrix[mr][mc] = dragging_piece
            draw_board_from_matrix(matrix)
            corrected_entry.delete(0, tk.END)
            corrected_entry.insert(0, matrix_to_fen(matrix))
            is_correct_var.set("False")
            on_correctness_change()
        
        active_piece = dragging_piece
        select_palette_piece(active_piece)
        
        if drag_image_id: board_canvas.delete(drag_image_id)
        drag_image_id, dragging_piece = None, None
        root.unbind("<Motion>")
        root.unbind("<ButtonRelease-1>")

    # ---------- CONTROL BUTTONS (FLIP, RESET, etc.) ----------
    def toggle_flip():
        nonlocal board_flipped
        board_flipped = not board_flipped
        draw_board_from_matrix(matrix)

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
        pawn_direction_flipped = False

    # ---------- UI BUILD ----------
    # Header and main frames
    lbl_image_name = tk.Label(root, text="", font=("Segoe UI", 16, "bold"), fg="white", bg="#2C2F33")
    lbl_image_name.pack(pady=8)
    boards_frame = tk.Frame(root, bg="#2C2F33")
    boards_frame.pack(pady=6)
    img_label = tk.Label(boards_frame, bg="#2C2F33")
    img_label.grid(row=0, column=0, padx=12)
    board_canvas = tk.Canvas(boards_frame, width=local_board_side, height=local_board_side, bg="#2C2F33", highlightthickness=0)
    board_canvas.grid(row=0, column=1, padx=12)
    board_canvas.bind("<Button-1>", on_board_click)
    lbl_fen = tk.Label(root, text="", wraplength=900, font=("Consolas", 11), fg="#99AAB5", bg="#2C2F33", justify="left")
    lbl_fen.pack(pady=6)

    # Piece palette
    palette_frame = tk.Frame(root, bg="#2C2F33")
    palette_frame.pack(pady=8)
    palette_keys = ["wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk", None]
    piece_buttons = {}
    for pk in palette_keys:
        img = piece_images.get(pk, eraser_img)
        w = tk.Label(palette_frame, image=img, bg="#2C2F33", bd=0, relief="flat")
        w.image = img
        w.bind("<Button-1>", lambda e, k=pk: select_palette_piece(k))
        w.bind("<ButtonPress-1>", lambda e, k=pk: start_drag_from_palette(e, k))
        w.pack(side="left", padx=4)
        piece_buttons[pk] = w

    # Controls for correctness and FEN correction
    controls_frame = tk.Frame(root, bg="#2C2F33")
    controls_frame.pack(pady=6)
    is_correct_var = tk.StringVar(value="")
    corrected_entry = tk.Entry(root, width=90, font=("Segoe UI", 10))

    def apply_changes():
        """Saves the current UI state (correctness, FEN) to the in-memory DataFrame."""
        with df_lock:
            if df.empty or current_index[0] >= len(df):
                return
            idx = current_index[0]
            v = is_correct_var.get()
            if v == "True":
                df.at[idx, "is_correct"] = True
                df.at[idx, "fen_corrected"] = None
            elif v == "False":
                df.at[idx, "is_correct"] = False
                df.at[idx, "fen_corrected"] = corrected_entry.get().strip() or None
            else: # "Unknown"
                df.at[idx, "is_correct"] = None
                df.at[idx, "fen_corrected"] = None
        status_lbl.config(text=f"Changes for record {idx+1} cached.")

    def on_correctness_change():
        if is_correct_var.get() == "False":
            corrected_entry.pack(pady=6)
        else:
            corrected_entry.pack_forget()

    style_btn = {"font": ("Segoe UI", 10), "bg": "lightgray", "fg": "black", "relief": "flat", "width": 18, "height": 1, "activeforeground":"white", "activebackground":"gray"}
    
    tk.Radiobutton(controls_frame, text="Correct", variable=is_correct_var, value="True", command=on_correctness_change, bg="#2C2F33", fg="white", selectcolor="#7289DA").grid(row=0, column=0, padx=6)
    tk.Radiobutton(controls_frame, text="Incorrect", variable=is_correct_var, value="False", command=on_correctness_change, bg="#2C2F33", fg="white", selectcolor="#7289DA").grid(row=0, column=1, padx=6)
    tk.Radiobutton(controls_frame, text="Unknown", variable=is_correct_var, value="", command=on_correctness_change, bg="#2C2F33", fg="white", selectcolor="#7289DA").grid(row=0, column=2, padx=6)

    misc_frame = tk.Frame(root, bg="#2C2F33")
    misc_frame.pack(pady=4)
    tk.Button(misc_frame, text="Reset to Generated", command=reset_to_generated, **style_btn).grid(row=0, column=0, padx=6)
    tk.Button(misc_frame, text="Flip Board", command=toggle_flip, **style_btn).grid(row=0, column=1, padx=6)
    tk.Button(misc_frame, text="Flip Pawn Direction", command=toggle_pawn_direction, **style_btn).grid(row=0, column=2, padx=6)
    tk.Button(misc_frame, text="Send Corrected to Server", command=lambda:send_corrected_fen_to_server(corrected_entry.get().strip()), **style_btn).grid(row=0, column=3, padx=6)
    player_var = tk.StringVar(value="w")  # default white
    player_dropdown = ttk.Combobox(misc_frame, textvariable=player_var, values=["w", "b"], width=5)
    player_dropdown.grid(row=0, column=5, padx=6)

    tk.Button(misc_frame, text="Send Corrected to normal", command=lambda:send_corrected_fen_to_server(corrected_entry.get().strip(),server=2,get_player="b" if player_var.get().strip() == "w" else "w"), **style_btn).grid(row=0, column=4, padx=6)

    # Navigation
    nav_frame = tk.Frame(root, bg="#2C2F33")
    nav_frame.pack(pady=8)

    def navigate(direction):
        apply_changes() # Save before moving
        with df_lock:
            if df.empty: return
            new_idx = max(0, min(len(df) - 1, current_index[0] + direction))
        load_entry(new_idx)

    def go_latest():
        apply_changes() # Save before moving
        with df_lock:
            if df.empty: return
            new_idx = len(df) - 1
        load_entry(new_idx)

    tk.Button(nav_frame, text="<< Back", command=lambda: navigate(-1), **style_btn).grid(row=0, column=0, padx=6)
    tk.Button(nav_frame, text="Go to Latest", command=go_latest, **style_btn).grid(row=0, column=1, padx=6)
    tk.Button(nav_frame, text="Next >>", command=lambda: navigate(1), **style_btn).grid(row=0, column=2, padx=6)

    status_lbl = tk.Label(root, text="", font=("Segoe UI", 10), fg="#99AAB5", bg="#2C2F33")
    status_lbl.pack(pady=6)
    img_label._photo = None

    # ---------- DATA LOADING AND UI REFRESH LOGIC ----------
    def load_entry(index):
        nonlocal matrix, pawn_direction_flipped
        with df_lock:
            if df.empty or index >= len(df):
                show_welcome()
                return
            row = df.iloc[index].to_dict()

        lbl_image_name.config(text=f"Image: {row['image_name']} | Color: {row['user_color']} | Mode: {row['game_type']}")
        lbl_fen.config(text=f"Generated FEN: {row['fen']}")

        img_path = os.path.join(RAW_DIR, f"{row['image_name']}.jpg")
        if save_files and os.path.exists(img_path):
            try:
                pil_img = Image.open(img_path)
                pil_img.thumbnail((480, 480))
                tk_img = ImageTk.PhotoImage(pil_img)
                img_label.config(image=tk_img)
                img_label._photo = tk_img
            except Exception as e:
                img_label.config(image="", text=f"(Error loading image: {e})"); img_label._photo = None
        else:
            img_label.config(image="", text="(Image not saved)"); img_label._photo = None

        is_correct = row.get("is_correct")
        is_correct_var.set(str(is_correct) if isinstance(is_correct, bool) else "")

        fen_to_use = row.get("fen_corrected") or row.get("fen", "")
        corrected_entry.delete(0, tk.END)
        corrected_entry.insert(0, fen_to_use)
        on_correctness_change()

        current_index[0] = index
        hide_welcome()
        pawn_direction_flipped = False
        
        with df_lock:
            status_lbl.config(text=f"Record {index + 1} / {len(df)}")

        matrix = parse_fen_to_matrix(fen_to_use)
        draw_board_from_matrix(matrix)
        select_palette_piece(None)

    def show_welcome():
        lbl_image_name.config(text="Welcome to the FEN Browser!")
        qr_tk_img = get_qr_code()
        if qr_tk_img:
            img_label.config(image=qr_tk_img, text=""); img_label._photo = qr_tk_img
        else:
            img_label.config(image="", text="(QR code unavailable)"); img_label._photo = None
        lbl_fen.config(text="Waiting for the first image upload...")
        welcome_shown[0] = True

    def hide_welcome():
        welcome_shown[0] = False

    def periodic_refresh():
        """Checks the queue for new records and refreshes the UI."""
        try:
            msg = ui_queue.get_nowait()
            if isinstance(msg, dict) and msg.get("type") == "new_record":
                # BUG FIX 4: Apply changes for the current record before loading the new one
                apply_changes()
                
                # Load the new entry that was just added
                with df_lock:
                    idx = len(df) - 1
                load_entry(idx)
        except queue.Empty:
            pass # No new messages, continue
        except Exception as e:
            print(f"[WARN] periodic_refresh error: {e}")

        root.after(300, periodic_refresh)

    def on_close():
        """Handles window close event, ensuring data is saved."""
        apply_changes() # Final save of any pending changes
        save_df_to_csv()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    # Initial UI state
    with df_lock:
        if not df.empty:
            load_entry(0)
        else:
            show_welcome()

    periodic_refresh()
    root.mainloop()


# ============ SAVE ON EXIT ============
@atexit.register
def final_save():
    """A final attempt to save the CSV when the script exits."""
    print("[INFO] Script is exiting. Performing final save...")
    save_df_to_csv()

# ============ STARTUP ============
def run_api():
    """Runs the FastAPI server."""
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    # Start FastAPI in a daemon thread
    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()
    
    # Run Tkinter UI on the main thread
    start_tkinter_ui()
