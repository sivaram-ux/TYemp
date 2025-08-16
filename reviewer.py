import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import os
from PIL import Image, ImageTk, ImageDraw
import json
import cv2
import numpy as np
from datetime import datetime


class ChessPositionReviewer:
    def __init__(self):
        # Configuration
        self.CSV_PATH = "pics_analysis_csv.csv"
        self.RAW_DIR = "raw_pics"
        self.PIECE_FOLDER = "chess.com pieces"
        self.square_size = 64
        self.board_side = self.square_size * 8
        
        # Updated columns with new training column
        self.COLUMNS = ["timestamp", "image_name", "user_color", "game_type", "coords", 
                       "fen", "is_correct", "fen_corrected", "use_for_training"]
        
        # Data
        self.df = pd.DataFrame()
        self.current_index = 0
        self.unsaved_changes = False
        
        # UI State
        self.board_flipped = False
        self.piece_images = {}
        self.matrix = [[None for _ in range(8)] for _ in range(8)]
        
        # Drag and drop state
        self.active_piece = None
        self.dragging_piece = None
        self.drag_image_id = None
        
        # Load data first
        self.load_data()
        
        # Create root window first, then load images, then setup rest of UI
        self.root = tk.Tk()
        self.root.title("Chess Position Training Data Reviewer")
        self.root.configure(bg="#2C2F33")
        self.root.geometry("1600x1100")
        
        self.load_piece_images()  # Now this can create images safely
        self.setup_ui_components()  # Setup UI components after root creation
        
        if not self.df.empty:
            self.load_record(0)
        else:
            self.show_no_data_message()


    def load_data(self):
        """Load data from CSV, adding use_for_training column if it doesn't exist"""
        if os.path.exists(self.CSV_PATH):
            try:
                self.df = pd.read_csv(self.CSV_PATH, converters={'image_name': str})
                
                # Add use_for_training column if it doesn't exist
                if 'use_for_training' not in self.df.columns:
                    self.df['use_for_training'] = None  # Will be True/False/None
                
                # Ensure all required columns exist
                for col in self.COLUMNS:
                    if col not in self.df.columns:
                        self.df[col] = None
                        
                print(f"[INFO] Loaded {len(self.df)} records from {self.CSV_PATH}")
            except Exception as e:
                print(f"[ERROR] Failed to load CSV: {e}")
                messagebox.showerror("Error", f"Failed to load CSV: {e}")
                self.df = pd.DataFrame(columns=self.COLUMNS)
        else:
            print(f"[INFO] CSV file {self.CSV_PATH} not found. Starting with empty dataset.")
            self.df = pd.DataFrame(columns=self.COLUMNS)


    def save_data(self):
        """Save the current DataFrame to CSV"""
        try:
            # Ensure the DataFrame has all required columns in the correct order
            self.df = self.df.reindex(columns=self.COLUMNS, fill_value=None)
            self.df.to_csv(self.CSV_PATH, index=False)
            self.unsaved_changes = False
            self.status_label.config(text=f"✓ Saved {len(self.df)} records to {self.CSV_PATH}")
            print(f"[INFO] Saved {len(self.df)} records to {self.CSV_PATH}")
        except Exception as e:
            print(f"[ERROR] Failed to save CSV: {e}")
            messagebox.showerror("Error", f"Failed to save CSV: {e}")


    def load_piece_images(self):
        """Load chess piece images"""
        self.piece_images = {}
        if not os.path.exists(self.PIECE_FOLDER):
            print(f"[WARN] Piece folder {self.PIECE_FOLDER} not found")
            return
            
        for color in ["w", "b"]:
            for piece in ["p", "n", "b", "r", "q", "k"]:
                key = f"{color}{piece}"
                path = os.path.join(self.PIECE_FOLDER, f"{key}.png")
                if os.path.exists(path):
                    try:
                        pil = Image.open(path).convert("RGBA").resize(
                            (self.square_size, self.square_size), Image.LANCZOS)
                        self.piece_images[key] = ImageTk.PhotoImage(pil)
                    except Exception as e:
                        print(f"[WARN] Could not load piece {path}: {e}")
        
        # Create eraser image
        self.eraser_img = self.make_eraser_image()


    def make_eraser_image(self):
        """Create an eraser image for removing pieces"""
        pil = Image.new("RGBA", (self.square_size, self.square_size), (0, 0, 0, 0))
        d = ImageDraw.Draw(pil)
        d.line((6, 6, self.square_size - 6, self.square_size - 6), fill=(200, 200, 200, 255), width=3)
        d.line((6, self.square_size - 6, self.square_size - 6, 6), fill=(200, 200, 200, 255), width=3)
        return ImageTk.PhotoImage(pil)


    def setup_ui_components(self):
        """Setup the UI components (root window already created)"""
        # Header with record info and navigation
        self.setup_header()
        
        # Main content area
        self.setup_main_content()
        
        # Review controls
        self.setup_review_controls()
        
        # Navigation and action buttons
        self.setup_navigation()
        
        # Status bar
        self.setup_status_bar()
        
        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)


    def setup_header(self):
        """Setup header with record information"""
        header_frame = tk.Frame(self.root, bg="#2C2F33")
        header_frame.pack(fill="x", padx=10, pady=5)
        
        # Record info
        self.record_info_label = tk.Label(
            header_frame, 
            text="No data loaded", 
            font=("Segoe UI", 14, "bold"), 
            fg="white", 
            bg="#2C2F33"
        )
        self.record_info_label.pack(side="left")
        
        # Record counter
        self.record_counter_label = tk.Label(
            header_frame,
            text="",
            font=("Segoe UI", 12),
            fg="#99AAB5",
            bg="#2C2F33"
        )
        self.record_counter_label.pack(side="right")


    def setup_main_content(self):
        """Setup main content area with images and chess board"""
        main_frame = tk.Frame(self.root, bg="#2C2F33")
        main_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        # Left panel - Original image
        left_panel = tk.Frame(main_frame, bg="#2C2F33")
        left_panel.pack(side="left", fill="both", padx=(0, 10))
        
        tk.Label(left_panel, text="Original Image", font=("Segoe UI", 12, "bold"), 
                fg="white", bg="#2C2F33").pack(pady=(0, 5))
        
        self.original_image_label = tk.Label(left_panel, bg="#2C2F33", text="No image")
        self.original_image_label.pack()
        
        # Image info
        self.image_info_label = tk.Label(
            left_panel, text="", font=("Segoe UI", 10), 
            fg="#99AAB5", bg="#2C2F33", wraplength=400
        )
        self.image_info_label.pack(pady=(10, 0))
        
        # Right panel - Chess board and details
        right_panel = tk.Frame(main_frame, bg="#2C2F33")
        right_panel.pack(side="right", fill="both", expand=True)
        
        # Chess board area
        board_container = tk.Frame(right_panel, bg="#2C2F33")
        board_container.pack(pady=(0, 10))
        
        # Board and palette side by side
        board_area = tk.Frame(board_container, bg="#2C2F33")
        board_area.pack()
        
        # Chess board
        board_frame = tk.Frame(board_area, bg="#2C2F33")
        board_frame.pack(side="left", padx=(0, 20))
        
        tk.Label(board_frame, text="Generated Chess Position", 
                font=("Segoe UI", 12, "bold"), fg="white", bg="#2C2F33").pack(pady=(0, 5))
        
        self.board_canvas = tk.Canvas(
            board_frame, 
            width=self.board_side, 
            height=self.board_side, 
            bg="#2C2F33", 
            highlightthickness=1,
            highlightbackground="#7289DA"
        )
        self.board_canvas.pack()
        self.board_canvas.bind("<Button-1>", self.on_board_click)
        
        # Board controls
        board_controls = tk.Frame(board_frame, bg="#2C2F33")
        board_controls.pack(pady=(5, 0))
        
        tk.Button(board_controls, text="Flip Board", command=self.flip_board,
                 bg="#7289DA", fg="white", font=("Segoe UI", 9)).pack(side="left", padx=2)
        
        tk.Button(board_controls, text="Reset to Original", command=self.reset_to_original,
                 bg="#FAA61A", fg="white", font=("Segoe UI", 9)).pack(side="left", padx=2)
        
        # Piece palette
        self.setup_piece_palette(board_area)
        
        # FEN info
        fen_frame = tk.Frame(right_panel, bg="#2C2F33")
        fen_frame.pack(fill="x", pady=(0, 10))
        
        tk.Label(fen_frame, text="Generated FEN:", font=("Segoe UI", 10, "bold"),
                fg="white", bg="#2C2F33").pack(anchor="w")
        
        self.fen_text = tk.Text(fen_frame, height=3, wrap="word", font=("Consolas", 9),
                               bg="#40444B", fg="#DCDDDE", insertbackground="white")
        self.fen_text.pack(fill="x", pady=(5, 0))
        
        # Corrected FEN (if exists)
        tk.Label(fen_frame, text="Corrected FEN:", font=("Segoe UI", 10, "bold"),
                fg="white", bg="#2C2F33").pack(anchor="w", pady=(10, 0))
        
        self.corrected_fen_text = tk.Text(fen_frame, height=3, wrap="word", font=("Consolas", 9),
                                         bg="#40444B", fg="#DCDDDE", insertbackground="white")
        self.corrected_fen_text.pack(fill="x", pady=(5, 0))


    def setup_piece_palette(self, parent):
        """Setup piece palette for drag and drop"""
        palette_frame = tk.Frame(parent, bg="#2C2F33")
        palette_frame.pack(side="left", fill="y")
        
        tk.Label(palette_frame, text="Piece Palette", font=("Segoe UI", 12, "bold"), 
                fg="white", bg="#2C2F33").pack(pady=(0, 10))
        
        # Create palette with pieces
        palette_keys = [
            ["wk", "wq", "wr", "wb", "wn", "wp"],
            ["bk", "bq", "br", "bb", "bn", "bp"],
            [None]  # Eraser
        ]
        
        self.piece_buttons = {}
        
        for row in palette_keys:
            row_frame = tk.Frame(palette_frame, bg="#2C2F33")
            row_frame.pack(pady=2)
            
            for piece_key in row:
                if piece_key is None:
                    img = self.eraser_img
                    label_text = "Eraser"
                else:
                    img = self.piece_images.get(piece_key, self.eraser_img)
                    label_text = piece_key
                
                piece_label = tk.Label(row_frame, image=img, bg="#2C2F33", 
                                     relief="flat", bd=0, cursor="hand2")
                piece_label.pack(side="left", padx=2)
                
                # Bind drag events
                piece_label.bind("<Button-1>", lambda e, pk=piece_key: self.select_palette_piece(pk))
                piece_label.bind("<ButtonPress-1>", lambda e, pk=piece_key: self.start_drag_from_palette(e, pk))
                
                self.piece_buttons[piece_key] = piece_label
                
                # Add tooltip
                self.create_tooltip(piece_label, label_text)


    def create_tooltip(self, widget, text):
        """Create a tooltip for a widget"""
        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
            label = tk.Label(tooltip, text=text, background="#FFFFE0", 
                           relief="solid", borderwidth=1, font=("Segoe UI", 8))
            label.pack()
            widget.tooltip = tooltip
            
        def on_leave(event):
            if hasattr(widget, 'tooltip'):
                widget.tooltip.destroy()
                del widget.tooltip
                
        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)


    def select_palette_piece(self, piece_key):
        """Select a piece from the palette"""
        self.active_piece = piece_key
        # Update visual feedback
        for pk, btn in self.piece_buttons.items():
            if pk == piece_key:
                btn.config(relief="sunken", bd=2)
            else:
                btn.config(relief="flat", bd=0)


    def start_drag_from_palette(self, event, piece_key):
        """Start dragging a piece from the palette"""
        self.dragging_piece = piece_key
        self.active_piece = piece_key
        
        # Create drag image on board canvas
        canvas_x = event.x_root - self.board_canvas.winfo_rootx()
        canvas_y = event.y_root - self.board_canvas.winfo_rooty()
        
        img = self.piece_images.get(piece_key, self.eraser_img)
        self.drag_image_id = self.board_canvas.create_image(
            canvas_x, canvas_y, image=img, anchor="center", tags=("drag",)
        )
        
        # Bind motion and release events
        self.root.bind("<Motion>", self.update_drag)
        self.root.bind("<ButtonRelease-1>", self.end_drag)


    def update_drag(self, event):
        """Update drag image position"""
        if self.drag_image_id:
            canvas_x = event.x_root - self.board_canvas.winfo_rootx()
            canvas_y = event.y_root - self.board_canvas.winfo_rooty()
            self.board_canvas.coords(self.drag_image_id, canvas_x, canvas_y)


    def end_drag(self, event):
        """End dragging and place piece"""
        if self.drag_image_id:
            canvas_x = event.x_root - self.board_canvas.winfo_rootx()
            canvas_y = event.y_root - self.board_canvas.winfo_rooty()
            
            # Check if drop is on the board
            if 0 <= canvas_x < self.board_side and 0 <= canvas_y < self.board_side:
                col = int(canvas_x // self.square_size)
                row = int(canvas_y // self.square_size)
                
                # Convert display coordinates to matrix coordinates
                matrix_row = (7 - row) if self.board_flipped else row
                matrix_col = (7 - col) if self.board_flipped else col
                
                if 0 <= matrix_row < 8 and 0 <= matrix_col < 8:
                    self.matrix[matrix_row][matrix_col] = self.dragging_piece
                    self.update_corrected_fen()
                    self.draw_board()
            
            # Clean up
            self.board_canvas.delete(self.drag_image_id)
            self.drag_image_id = None
            
        # Clean up drag state
        self.dragging_piece = None
        self.root.unbind("<Motion>")
        self.root.unbind("<ButtonRelease-1>")
        
        # Update palette selection
        self.select_palette_piece(self.active_piece)


    def on_board_click(self, event):
        """Handle board clicks to place pieces"""
        if self.active_piece is not None:
            col = int(event.x // self.square_size)
            row = int(event.y // self.square_size)
            
            # Convert display coordinates to matrix coordinates
            matrix_row = (7 - row) if self.board_flipped else row
            matrix_col = (7 - col) if self.board_flipped else col
            
            if 0 <= matrix_row < 8 and 0 <= matrix_col < 8:
                self.matrix[matrix_row][matrix_col] = self.active_piece
                self.update_corrected_fen()
                self.draw_board()


    def update_corrected_fen(self):
        """Update the corrected FEN when board is modified"""
        new_fen = self.matrix_to_fen(self.matrix)
        self.corrected_fen_text.delete(1.0, tk.END)
        self.corrected_fen_text.insert(1.0, new_fen)
        
        # Update the dataframe
        if not self.df.empty and self.current_index < len(self.df):
            self.df.at[self.current_index, 'fen_corrected'] = new_fen
            self.df.at[self.current_index, 'is_correct'] = False  # Mark as corrected
            self.unsaved_changes = True
            self.update_status_with_changes()


    def setup_review_controls(self):
        """Setup review and training decision controls"""
        review_frame = tk.LabelFrame(self.root, text="Review & Training Decision", 
                                   font=("Segoe UI", 11, "bold"), fg="white", bg="#2C2F33")
        review_frame.pack(fill="x", padx=10, pady=10)
        
        # Current status
        status_frame = tk.Frame(review_frame, bg="#2C2F33")
        status_frame.pack(fill="x", pady=5)
        
        tk.Label(status_frame, text="Current Status:", font=("Segoe UI", 10, "bold"),
                fg="white", bg="#2C2F33").pack(side="left")
        
        self.current_status_label = tk.Label(status_frame, text="Unknown", 
                                           font=("Segoe UI", 10), fg="#99AAB5", bg="#2C2F33")
        self.current_status_label.pack(side="left", padx=(10, 0))
        
        # Training decision - just radio buttons
        decision_frame = tk.Frame(review_frame, bg="#2C2F33")
        decision_frame.pack(fill="x", pady=10)
        
        self.training_var = tk.StringVar(value="")
        
        tk.Label(decision_frame, text="Use for Training:", font=("Segoe UI", 11, "bold"),
                fg="white", bg="#2C2F33").pack(side="left")
        
        # Radio buttons for training decision with proper colors
        radio_frame = tk.Frame(decision_frame, bg="#2C2F33")
        radio_frame.pack(side="left", padx=(20, 0))
        
        tk.Radiobutton(radio_frame, text="✓ Yes - Use for Training", 
                      variable=self.training_var, value="True",
                      bg="#2C2F33", fg="#43B581", selectcolor="#43B581",
                      font=("Segoe UI", 10), activebackground="#2C2F33",
                      activeforeground="#43B581",
                      command=self.on_training_decision_change).pack(anchor="w")
        
        tk.Radiobutton(radio_frame, text="✗ No - Don't Use (Blunder/Poor Quality)", 
                      variable=self.training_var, value="False",
                      bg="#2C2F33", fg="#F04747", selectcolor="#F04747",
                      font=("Segoe UI", 10), activebackground="#2C2F33",
                      activeforeground="#F04747",
                      command=self.on_training_decision_change).pack(anchor="w")
        
        tk.Radiobutton(radio_frame, text="? Undecided", 
                      variable=self.training_var, value="",
                      bg="#2C2F33", fg="#FAA61A", selectcolor="#FAA61A",
                      font=("Segoe UI", 10), activebackground="#2C2F33",
                      activeforeground="#FAA61A",
                      command=self.on_training_decision_change).pack(anchor="w")


    def setup_navigation(self):
        """Setup navigation and action buttons"""
        nav_frame = tk.Frame(self.root, bg="#2C2F33")
        nav_frame.pack(fill="x", padx=10, pady=5)
        
        # Navigation buttons
        nav_buttons = tk.Frame(nav_frame, bg="#2C2F33")
        nav_buttons.pack(side="left")
        
        button_style = {"font": ("Segoe UI", 10), "height": 1, "width": 12, 
                       "bg": "#7289DA", "fg": "white", "relief": "flat"}
        
        tk.Button(nav_buttons, text="◀◀ First", command=self.go_first, **button_style).pack(side="left", padx=2)
        tk.Button(nav_buttons, text="◀ Previous", command=self.go_previous, **button_style).pack(side="left", padx=2)
        tk.Button(nav_buttons, text="Next ▶", command=self.go_next, **button_style).pack(side="left", padx=2)
        tk.Button(nav_buttons, text="Last ▶▶", command=self.go_last, **button_style).pack(side="left", padx=2)
        
        # Jump to record
        jump_frame = tk.Frame(nav_buttons, bg="#2C2F33")
        jump_frame.pack(side="left", padx=(20, 0))
        
        tk.Label(jump_frame, text="Go to:", fg="white", bg="#2C2F33").pack(side="left")
        self.jump_entry = tk.Entry(jump_frame, width=6, font=("Segoe UI", 10))
        self.jump_entry.pack(side="left", padx=2)
        self.jump_entry.bind("<Return>", self.jump_to_record)
        
        tk.Button(jump_frame, text="Go", command=self.jump_to_record,
                 font=("Segoe UI", 9), bg="#7289DA", fg="white").pack(side="left", padx=2)
        
        # Action buttons - simplified
        action_buttons = tk.Frame(nav_frame, bg="#2C2F33")
        action_buttons.pack(side="right")
        
        tk.Button(action_buttons, text="💾 Save All Changes", command=self.save_data,
                 font=("Segoe UI", 10), bg="#43B581", fg="white", width=15).pack(side="right", padx=2)
        
        # Menu button for additional options
        menu_button = tk.Menubutton(action_buttons, text="📋 Options", 
                                   font=("Segoe UI", 10), bg="#FAA61A", fg="white", width=10)
        menu_button.pack(side="right", padx=2)
        
        # Create dropdown menu
        menu = tk.Menu(menu_button, tearoff=0)
        menu_button.config(menu=menu)
        
        menu.add_command(label="Export Training Data Only", command=self.export_training_data)
        menu.add_command(label="Export All Data", command=self.export_all_data)
        menu.add_separator()
        menu.add_command(label="Show Statistics", command=self.show_statistics)


    def setup_status_bar(self):
        """Setup status bar"""
        self.status_label = tk.Label(self.root, text="Ready", font=("Segoe UI", 9),
                                   fg="#99AAB5", bg="#2C2F33", anchor="w")
        self.status_label.pack(fill="x", padx=10, pady=2)


    def load_record(self, index):
        """Load and display a specific record"""
        if self.df.empty or index < 0 or index >= len(self.df):
            return
            
        self.current_index = index
        row = self.df.iloc[index]
        
        # Update header
        self.record_info_label.config(
            text=f"Image: {row['image_name']} | Color: {row['user_color']} | Mode: {row['game_type']} | {row['timestamp']}"
        )
        self.record_counter_label.config(text=f"Record {index + 1} of {len(self.df)}")
        
        # Load original image
        self.load_original_image(row['image_name'])
        
        # Update image info
        info_text = f"User Color: {row['user_color']}\nGame Mode: {row['game_type']}\nTimestamp: {row['timestamp']}"
        if pd.notna(row['coords']):
            try:
                coords = json.loads(row['coords'])
                info_text += f"\nCorners: {len(coords)} points"
            except:
                info_text += "\nCorners: Invalid format"
        self.image_info_label.config(text=info_text)
        
        # Load chess position - use corrected FEN if available, otherwise original
        fen_to_display = row['fen_corrected'] if pd.notna(row['fen_corrected']) and row['fen_corrected'].strip() else row['fen']
        self.load_chess_position(fen_to_display)
        
        # Update FEN displays
        self.fen_text.delete(1.0, tk.END)
        self.fen_text.insert(1.0, row['fen'] if pd.notna(row['fen']) else "No FEN generated")
        
        self.corrected_fen_text.delete(1.0, tk.END)
        corrected = row['fen_corrected'] if pd.notna(row['fen_corrected']) else ""
        self.corrected_fen_text.insert(1.0, corrected if corrected else "No corrections")
        
        # Update status
        self.update_current_status(row)
        
        # Update training decision
        training_value = row['use_for_training']
        if pd.isna(training_value):
            self.training_var.set("")
        else:
            self.training_var.set(str(training_value))


    def load_original_image(self, image_name):
        """Load and display the original image"""
        image_path = os.path.join(self.RAW_DIR, f"{image_name}.jpg")
        
        if os.path.exists(image_path):
            try:
                # Load and resize image
                pil_img = Image.open(image_path)
                pil_img.thumbnail((500, 500), Image.LANCZOS)
                
                # Convert to Tkinter format
                tk_img = ImageTk.PhotoImage(pil_img)
                self.original_image_label.config(image=tk_img, text="")
                self.original_image_label.image = tk_img  # Keep a reference
                
            except Exception as e:
                self.original_image_label.config(image="", text=f"Error loading image: {e}")
                self.original_image_label.image = None
        else:
            self.original_image_label.config(image="", text=f"Image not found:\n{image_path}")
            self.original_image_label.image = None


    def load_chess_position(self, fen):
        """Load and display the chess position from FEN"""
        if not fen or pd.isna(fen):
            self.draw_empty_board()
            return
            
        try:
            # Parse FEN to matrix
            board_part = fen.split()[0] if ' ' in fen else fen
            self.matrix = self.fen_to_matrix(board_part)
            self.draw_board()
        except Exception as e:
            print(f"Error parsing FEN: {e}")
            self.draw_empty_board()


    def fen_to_matrix(self, fen_board):
        """Convert FEN board part to 8x8 matrix"""
        matrix = []
        rows = fen_board.split('/')
        
        for row_str in rows:
            row = []
            for char in row_str:
                if char.isdigit():
                    row.extend([None] * int(char))
                else:
                    color = 'w' if char.isupper() else 'b'
                    piece = char.lower()
                    row.append(f"{color}{piece}")
            # Ensure row has exactly 8 squares
            while len(row) < 8:
                row.append(None)
            matrix.append(row[:8])  # Take only first 8 if somehow more
        
        # Ensure we have exactly 8 rows
        while len(matrix) < 8:
            matrix.append([None] * 8)
        
        return matrix[:8]


    def matrix_to_fen(self, matrix):
        """Convert matrix to FEN notation"""
        fen_rows = []
        for row in matrix:
            fen_row = ""
            empty_count = 0
            
            for cell in row:
                if cell is None:
                    empty_count += 1
                else:
                    if empty_count > 0:
                        fen_row += str(empty_count)
                        empty_count = 0
                    
                    color, piece = cell[0], cell[1]
                    fen_row += piece.upper() if color == 'w' else piece.lower()
            
            if empty_count > 0:
                fen_row += str(empty_count)
            
            fen_rows.append(fen_row)
        
        return "/".join(fen_rows) + " w - - 0 1"


    def draw_board(self):
        """Draw the chess board with pieces"""
        self.board_canvas.delete("all")
        
        # Colors
        light_color = "#F0D9B5"
        dark_color = "#B58863"
        
        # Draw squares
        for row in range(8):
            for col in range(8):
                x1 = col * self.square_size
                y1 = row * self.square_size
                x2 = x1 + self.square_size
                y2 = y1 + self.square_size
                
                color = light_color if (row + col) % 2 == 0 else dark_color
                self.board_canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")
        
        # Draw pieces
        for row in range(8):
            for col in range(8):
                matrix_row = (7 - row) if self.board_flipped else row
                matrix_col = (7 - col) if self.board_flipped else col
                
                if 0 <= matrix_row < 8 and 0 <= matrix_col < 8:
                    piece = self.matrix[matrix_row][matrix_col]
                    if piece and piece in self.piece_images:
                        x = col * self.square_size + self.square_size // 2
                        y = row * self.square_size + self.square_size // 2
                        self.board_canvas.create_image(x, y, image=self.piece_images[piece])
        
        # Draw coordinates
        self.draw_coordinates()


    def draw_coordinates(self):
        """Draw board coordinates"""
        files = "abcdefgh" if not self.board_flipped else "hgfedcba"
        ranks = "87654321" if not self.board_flipped else "12345678"
        
        # Files (a-h)
        for i, file in enumerate(files):
            x = i * self.square_size + self.square_size // 2
            y = self.board_side - 10
            self.board_canvas.create_text(x, y, text=file, fill="black", font=("Arial", 10, "bold"))
        
        # Ranks (1-8)
        for i, rank in enumerate(ranks):
            x = 10
            y = i * self.square_size + self.square_size // 2
            self.board_canvas.create_text(x, y, text=rank, fill="black", font=("Arial", 10, "bold"))


    def draw_empty_board(self):
        """Draw an empty chess board"""
        self.matrix = [[None for _ in range(8)] for _ in range(8)]
        self.draw_board()


    def flip_board(self):
        """Flip the chess board display"""
        self.board_flipped = not self.board_flipped
        self.draw_board()


    def reset_to_original(self):
        """Reset board to the original FEN"""
        if not self.df.empty and self.current_index < len(self.df):
            row = self.df.iloc[self.current_index]
            original_fen = row['fen']
            if pd.notna(original_fen):
                self.load_chess_position(original_fen)
                # Clear corrected FEN
                self.corrected_fen_text.delete(1.0, tk.END)
                self.corrected_fen_text.insert(1.0, "No corrections")
                
                # Update dataframe
                self.df.at[self.current_index, 'fen_corrected'] = None
                self.unsaved_changes = True
                self.update_status_with_changes()


    def update_current_status(self, row):
        """Update the current status display"""
        is_correct = row['is_correct']
        has_correction = pd.notna(row['fen_corrected']) and row['fen_corrected'].strip()
        
        if pd.isna(is_correct):
            status = "❓ Not reviewed"
            color = "#FAA61A"
        elif is_correct:
            status = "✅ Marked as correct"
            color = "#43B581"
        else:
            if has_correction:
                status = "⚠️ Has corrections"
                color = "#FAA61A"
            else:
                status = "❌ Marked as incorrect"
                color = "#F04747"
        
        self.current_status_label.config(text=status, fg=color)


    def on_training_decision_change(self):
        """Handle training decision change"""
        if self.df.empty:
            return
            
        value = self.training_var.get()
        if value == "":
            training_value = None
        elif value == "True":
            training_value = True
        else:
            training_value = False
            
        self.df.at[self.current_index, 'use_for_training'] = training_value
        self.unsaved_changes = True
        self.update_status_with_changes()


    def update_status_with_changes(self):
        """Update status to show unsaved changes"""
        if self.unsaved_changes:
            self.status_label.config(text="● Unsaved changes", fg="#FAA61A")
        else:
            self.status_label.config(text="All changes saved", fg="#43B581")


    # Navigation methods
    def go_first(self):
        if not self.df.empty:
            self.load_record(0)


    def go_previous(self):
        if not self.df.empty and self.current_index > 0:
            self.load_record(self.current_index - 1)


    def go_next(self):
        if not self.df.empty and self.current_index < len(self.df) - 1:
            self.load_record(self.current_index + 1)


    def go_last(self):
        if not self.df.empty:
            self.load_record(len(self.df) - 1)


    def jump_to_record(self, event=None):
        """Jump to a specific record number"""
        try:
            record_num = int(self.jump_entry.get())
            if 1 <= record_num <= len(self.df):
                self.load_record(record_num - 1)
                self.jump_entry.delete(0, tk.END)
            else:
                messagebox.showerror("Invalid Record", f"Please enter a number between 1 and {len(self.df)}")
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a valid number")


    def export_training_data(self):
        """Export records marked for training"""
        training_data = self.df[self.df['use_for_training'] == True]
        
        if training_data.empty:
            messagebox.showinfo("No Training Data", "No records have been marked for training yet.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            title="Export Training Data",
            initialvalue="chess_training_data.csv"
        )
        
        if filename:
            try:
                training_data.to_csv(filename, index=False)
                messagebox.showinfo("Export Complete", 
                                  f"Exported {len(training_data)} training records to {filename}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to export data: {e}")


    def export_all_data(self):
        """Export all data"""
        if self.df.empty:
            messagebox.showinfo("No Data", "No data to export.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            title="Export All Data",
            initialvalue="chess_all_data.csv"
        )
        
        if filename:
            try:
                self.df.to_csv(filename, index=False)
                messagebox.showinfo("Export Complete", 
                                  f"Exported {len(self.df)} records to {filename}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to export data: {e}")


    def show_statistics(self):
        """Show statistics about the data"""
        if self.df.empty:
            messagebox.showinfo("No Data", "No data available for statistics.")
            return
        
        # Calculate statistics
        total_records = len(self.df)
        training_yes = len(self.df[self.df['use_for_training'] == True])
        training_no = len(self.df[self.df['use_for_training'] == False])
        training_undecided = len(self.df[pd.isna(self.df['use_for_training'])])
        
        correct_positions = len(self.df[self.df['is_correct'] == True])
        incorrect_positions = len(self.df[self.df['is_correct'] == False])
        unreviewed_positions = len(self.df[pd.isna(self.df['is_correct'])])
        
        corrected_positions = len(self.df[pd.notna(self.df['fen_corrected']) & (self.df['fen_corrected'] != "")])
        
        # Create statistics window
        stats_window = tk.Toplevel(self.root)
        stats_window.title("Data Statistics")
        stats_window.configure(bg="#2C2F33")
        stats_window.geometry("400x300")
        stats_window.resizable(False, False)
        
        # Center the window
        stats_window.transient(self.root)
        stats_window.grab_set()
        
        # Statistics content
        stats_text = f"""
Dataset Statistics
================

Total Records: {total_records}

Training Decision:
  ✓ Use for Training: {training_yes} ({training_yes/total_records*100:.1f}%)
  ✗ Don't Use: {training_no} ({training_no/total_records*100:.1f}%)
  ? Undecided: {training_undecided} ({training_undecided/total_records*100:.1f}%)

Position Accuracy:
  ✓ Correct: {correct_positions} ({correct_positions/total_records*100:.1f}%)
  ✗ Incorrect: {incorrect_positions} ({incorrect_positions/total_records*100:.1f}%)
  ? Unreviewed: {unreviewed_positions} ({unreviewed_positions/total_records*100:.1f}%)

Corrections Made: {corrected_positions} ({corrected_positions/total_records*100:.1f}%)
        """
        
        text_widget = tk.Text(stats_window, bg="#40444B", fg="#DCDDDE", 
                             font=("Consolas", 11), wrap="word", padx=20, pady=20)
        text_widget.pack(fill="both", expand=True, padx=10, pady=10)
        text_widget.insert("1.0", stats_text)
        text_widget.config(state="disabled")
        
        # Close button
        tk.Button(stats_window, text="Close", command=stats_window.destroy,
                 bg="#7289DA", fg="white", font=("Segoe UI", 10)).pack(pady=10)


    def show_no_data_message(self):
        """Show message when no data is available"""
        self.record_info_label.config(text="No data available")
        self.record_counter_label.config(text="0 records")
        self.original_image_label.config(image="", text="No images to review")
        self.draw_empty_board()
        self.fen_text.delete(1.0, tk.END)
        self.corrected_fen_text.delete(1.0, tk.END)


    def on_closing(self):
        """Handle application closing"""
        if self.unsaved_changes:
            result = messagebox.askyesnocancel(
                "Unsaved Changes", 
                "You have unsaved changes. Do you want to save before closing?"
            )
            if result is True:  # Yes, save
                self.save_data()
            elif result is None:  # Cancel
                return
        
        self.root.destroy()


    def run(self):
        """Start the application"""
        self.root.mainloop()


if __name__ == "__main__":
    app = ChessPositionReviewer()
    app.run()
