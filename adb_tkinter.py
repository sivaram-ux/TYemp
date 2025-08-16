import tkinter as tk
from tkinter import ttk, messagebox
import subprocess, os
from PIL import Image
import pyperclip
import requests
import numpy as np
import threading
from sampletest import from_wraped_board  # your function
import cv2
RAW_DIR = "raw_picss"
os.makedirs(RAW_DIR, exist_ok=True)

# Crop rectangle
x1, y1, x2, y2 = 30, 987, 1049, 2007

def capture_and_process(mode, color, first_move):
    try:
        # 1. Capture screenshot
        subprocess.run(["adb", "shell", "screencap", "-p", "/sdcard/screen.png"], check=True)
        local_path = os.path.join(RAW_DIR, "screen.png")
        subprocess.run(["adb", "pull", "/sdcard/screen.png", local_path], check=True)

        # 2. Crop
        img_pil = Image.open(local_path).convert("RGB")
        cropped = img_pil.crop((x1, y1, x2, y2))
        #cropped.save("picss/cropped_board.png")
        cropped_bgr = cv2.cvtColor(np.array(cropped), cv2.COLOR_RGB2BGR)
        # 3. Extract FEN
        fen = from_wraped_board(cropped_bgr)
        fen_with_turn = f"{fen} {'w' if first_move == 'You' else 'b'} - - 0 1"
        pyperclip.copy(fen_with_turn)


        # 4. Send request
        if mode == "Puzzle":
            url = "http://127.0.0.1:9756/add_puzzle"
            payload = {"fen": fen_with_turn}
        else:
            url = "http://127.0.0.1:5677/new_game"
            payload = {"fen": fen_with_turn, "play_as": color.lower()}

        resp = requests.post(url, json=payload)

        if resp.status_code == 200:
            print(f"sent to {mode}")
        else:
            root.after(0, lambda: messagebox.showerror("Server Error",
                                f"Status: {resp.status_code}\nResponse: {resp.text}"))

    except Exception as e:
        err_msg = str(e)
        root.after(0, lambda msg=err_msg: messagebox.showerror("Error", msg))

def run_capture():
    mode = mode_var.get()
    color = color_var.get()
    first_move = move_var.get()
    threading.Thread(target=capture_and_process, args=(mode, color, first_move), daemon=True).start()

# --- Tkinter UI ---
root = tk.Tk()
root.title("Chess Automation")

mode_var = tk.StringVar(value="Normal")
color_var = tk.StringVar(value="White")
move_var = tk.StringVar(value="You")

ttk.Label(root, text="Mode:").grid(row=0, column=0, sticky="w")
ttk.Combobox(root, textvariable=mode_var, values=["Normal", "Puzzle"]).grid(row=0, column=1)

ttk.Label(root, text="Color:").grid(row=1, column=0, sticky="w")
ttk.Combobox(root, textvariable=color_var, values=["White", "Black"]).grid(row=1, column=1)

ttk.Label(root, text="First Move:").grid(row=2, column=0, sticky="w")
ttk.Combobox(root, textvariable=move_var, values=["You", "Opponent"]).grid(row=2, column=1)

ttk.Button(root, text="Capture & Send", command=run_capture).grid(row=3, column=0, columnspan=2, pady=10)

root.mainloop()
