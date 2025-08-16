# sampletest.py
import cv2
import json
import torch
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
from train_cnn import TinyCNN, IMG_SIZE, MODEL_SAVE_PATH, CLASS_MAP_PATH

# ---------- CONFIG ----------
IMG_PATH = "chess3.jpg"  # your chessboard image
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GHOST_LABELS = {"empty", "ghost"}  # adjust based on your dataset
# ----------------------------

# Mouse click storage
points = []

def mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point {len(points)}: {x}, {y}")

def select_corners(img):
    clone = img.copy()
    cv2.namedWindow("Select 4 Corners (TL, TR, BR, BL)")
    cv2.setMouseCallback("Select 4 Corners (TL, TR, BR, BL)", mouse_click)
    while True:
        cv2.imshow("Select 4 Corners (TL, TR, BR, BL)", clone)
        if cv2.waitKey(1) & 0xFF == 27 or len(points) >= 4:  # ESC to quit
            break
    cv2.destroyAllWindows()
    return points

def warp_board(img, pts):
    pts = np.array(pts, dtype="float32")
    (tl, tr, br, bl) = pts
    board_size = IMG_SIZE * 8
    dst = np.array([
        [0, 0],
        [board_size - 1, 0],
        [board_size - 1, board_size - 1],
        [0, board_size - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(img, M, (board_size, board_size))
    return warped

def split_into_tiles(board_img):
    tiles = []
    h, w = board_img.shape[:2]
    tile_h = h // 8
    tile_w = w // 8
    for row in range(8):
        for col in range(8):
            tile = board_img[row*tile_h:(row+1)*tile_h, col*tile_w:(col+1)*tile_w]
            tiles.append(tile)
    return tiles

def load_model():
    with open(CLASS_MAP_PATH, 'r') as f:
        maps = json.load(f)
    idx_to_label = {int(k): v for k, v in maps["idx_to_label"].items()}
    model = TinyCNN(num_classes=len(idx_to_label), img_size=IMG_SIZE).to(DEVICE)
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, idx_to_label

def predict_tiles(model, idx_to_label, tiles):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    predictions = []
    with torch.no_grad():
        for tile in tiles:
            img_pil = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
            outputs = model(tensor)
            pred_idx = outputs.argmax(dim=1).item()
            pred_label = idx_to_label[pred_idx]
            predictions.append(pred_label)
    return predictions

label_to_fen = {
    "w_rook_on_white": "R",
    "w_rook_on_black": "R",
    "w_knight_on_white": "N",
    "w_knight_on_black": "N",
    "w_bishop_on_white": "B",
    "w_bishop_on_black": "B",
    "w_queen_on_white": "Q",
    "w_queen_on_black": "Q",
    "w_king_on_white": "K",
    "w_king_on_black": "K",
    "w_pawn_on_white": "P",
    "w_pawn_on_black": "P",

    "b_rook_on_white": "r",
    "b_rook_on_black": "r",
    "b_knight_on_white": "n",
    "b_knight_on_black": "n",
    "b_bishop_on_white": "b",
    "b_bishop_on_black": "b",
    "b_queen_on_white": "q",
    "b_queen_on_black": "q",
    "b_king_on_white": "k",
    "b_king_on_black": "k",
    "b_pawn_on_white": "p",
    "b_pawn_on_black": "p",
}

def is_ghost(label):
    return label.startswith("ghost_") or label.startswith("empty")

def standard_notation(predictions):
    result = []
    for label in predictions:
        if is_ghost(label):
            result.append("empty")  # so FEN logic counts it as blank
        elif label in label_to_fen:
            result.append(label_to_fen[label])
        else:
            result.append("empty")  # unknowns treated as empty
    return result

def labels_to_fen(predictions,get_extras=True):
    fen_rows = []
    for r in range(8):
        row = predictions[r*8:(r+1)*8]
        fen_row = ""
        empty_count = 0
        for piece in row:
            if piece == "empty":
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_row += str(empty_count)
                    empty_count = 0
                fen_row += piece
        if empty_count > 0:
            fen_row += str(empty_count)
        fen_rows.append(fen_row)
    fen = "/".join(fen_rows)
    if get_extras:
        fen += " w - - 0 1"
    return fen

def main():
    img = cv2.imread(IMG_PATH)
    if img is None:
        raise FileNotFoundError(f"Image not found: {IMG_PATH}")

    print("Click top-left, top-right, bottom-right, bottom-left corners of the board")
    corners = select_corners(img)
    if len(corners) != 4:
        raise RuntimeError("Exactly 4 points required.")

    warped = warp_board(img, corners)
    tiles = split_into_tiles(warped)
    model, idx_to_label = load_model()
    preds = predict_tiles(model, idx_to_label, tiles)
    preds=standard_notation(preds)
    fen = labels_to_fen(preds)
    print("Predicted FEN:", fen)

def from_wraped_board(warped):
    tiles = split_into_tiles(warped)
    
    model, idx_to_label = load_model()
    preds = predict_tiles(model, idx_to_label, tiles)
    preds=standard_notation(preds)
    fen = labels_to_fen(preds,get_extras=False)
    print("Predicted FEN:", fen)
    return fen


if __name__ == "__main__":
    main()
