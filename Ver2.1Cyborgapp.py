import streamlit as st
import chess
import chess.svg
import torch
import torch.nn as nn
import random
import os
import time
from streamlit_image_coordinates import streamlit_image_coordinates
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPM

# --- 1. SETUP ---
st.set_page_config(page_title="TycoTal Clone", layout="wide")

# --- 2. BRAIN & AI LOGIC ---
class ChessNet(nn.Module):
    def __init__(self):
        super(ChessNet, self).__init__()
        self.fc1 = nn.Linear(768, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 1) 
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.sigmoid(self.fc4(x)) 
        return x

@st.cache_resource
def load_brain():
    if os.path.exists("my_brain.pt"):
        model = ChessNet()
        try:
            model.load_state_dict(torch.load("my_brain.pt", map_location=torch.device('cpu')))
            model.eval()
            return model
        except: pass
    return None

model = load_brain()

# --- 3. CHESS EVALUATION ---
PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000
}
PAWN_TABLE = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0
]

def board_to_tensor(fen):
    board = chess.Board(fen)
    pieces = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    layers = []
    for color in [chess.WHITE, chess.BLACK]:
        for p in pieces:
            layer = [0] * 64
            for i in list(board.pieces(p, color)):
                layer[i] = 1
            layers.extend(layer)
    return torch.tensor(layers, dtype=torch.float32)

def evaluate_board(board):
    nn_score = 0
    if model:
        tensor = board_to_tensor(board.fen())
        nn_score = (model(tensor).item() - 0.5) * 2000

    classic_score = 0
    for color in [chess.WHITE, chess.BLACK]:
        material = 0
        for piece_type in PIECE_VALUES:
            count = len(board.pieces(piece_type, color))
            material += count * PIECE_VALUES[piece_type]
            if piece_type == chess.PAWN:
                for sq in board.pieces(piece_type, color):
                    idx = sq if color == chess.WHITE else 63 - sq
                    material += PAWN_TABLE[idx]
        if color == chess.WHITE: classic_score += material
        else: classic_score -= material
    
    total = (0.1 * nn_score) + (0.9 * classic_score)
    return -total if board.turn == chess.BLACK else total

def get_smart_move(board, depth=100000000000000):
    best_move = None
    maximizing = (board.turn == chess.WHITE)
    best_val = -float('inf') if maximizing else float('inf')
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: board.is_capture(m), reverse=True)
    
    for move in moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move, "Checkmate!"
        val = evaluate_board(board) 
        board.pop()
        
        if maximizing and val > best_val:
            best_val = val
            best_move = move
        elif not maximizing and val < best_val:
            best_val = val
            best_move = move
            
    return best_move, f"Eval: {best_val:.0f}"

# --- 4. CLICK HELPER ---
def get_square_from_click(x, y, board_size=400):
    if x is None or y is None: return None
    square_size = board_size / 8
    file_idx = int(x // square_size)
    rank_idx = 7 - int(y // square_size)
    return chess.square(file_idx, rank_idx)

# --- 5. RENDER BOARD TO PNG (The Fix) ---
def render_to_file(board, selected_square=None):
    # 1. Create the SVG string
    squares_highlight = None
    if selected_square is not None:
        squares_highlight = chess.svg.Arrow(selected_square, selected_square, color="#0000ffcc")
    
    svg_string = chess.svg.board(
        board=board, 
        size=400, 
        lastmove=board.peek() if board.move_stack else None,
        check=board.king(board.turn) if board.is_check() else None,
        arrows=[squares_highlight] if squares_highlight else []
    )
    
    # 2. Save SVG temporarily
    svg_filename = "board_temp.svg"
    png_filename = "board_fixed.png"
    
    with open(svg_filename, "w") as f:
        f.write(svg_string)
        
    # 3. Convert SVG to PNG using svglib
    drawing = svg2rlg(svg_filename)
    renderPM.drawToFile(drawing, png_filename, fmt="PNG")
        
    return png_filename

# --- 6. MAIN APP ---
if 'board' not in st.session_state: st.session_state.board = chess.Board()
if 'selected_square' not in st.session_state: st.session_state.selected_square = None

board = st.session_state.board

st.title("♟️ TycoTal's Clone (Click-to-Move)")

col1, col2 = st.columns([1.2, 1])

with col1:
    # Generate the PNG file
    try:
        board_filename = render_to_file(board, st.session_state.selected_square)
        
        # Display the PNG
        value = streamlit_image_coordinates(
            board_filename,
            width=400,
            height=400,
            key=f"board_{len(board.move_stack)}_{st.session_state.selected_square}" 
        )

        # Handle Clicks
        if value:
            x, y = value['x'], value['y']
            clicked_square = get_square_from_click(x, y)
            
            if st.session_state.selected_square is None:
                piece = board.piece_at(clicked_square)
                if piece and piece.color == board.turn:
                    st.session_state.selected_square = clicked_square
                    st.rerun()
            else:
                from_sq = st.session_state.selected_square
                to_sq = clicked_square
                move = chess.Move(from_sq, to_sq)
                
                # Auto-promote to Queen
                if board.piece_at(from_sq) and board.piece_at(from_sq).piece_type == chess.PAWN:
                    if (chess.square_rank(to_sq) == 7 and board.turn == chess.WHITE) or \
                       (chess.square_rank(to_sq) == 0 and board.turn == chess.BLACK):
                        move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
                
                if move in board.legal_moves:
                    board.push(move)
                    st.session_state.selected_square = None
                    st.rerun()
                else:
                    # If clicked own piece, switch selection
                    piece = board.piece_at(to_sq)
                    if piece and piece.color == board.turn:
                        st.session_state.selected_square = to_sq
                        st.rerun()
                    else:
                        st.session_state.selected_square = None
                        st.rerun()
    except Exception as e:
        st.error(f"Rendering Error: {e}")
        st.info("Try installing dependencies: pip install svglib reportlab")

with col2:
    st.markdown("### Move History")
    history = []
    temp_board = chess.Board()
    for move in board.move_stack:
        history.append(temp_board.san(move))
        temp_board.push(move)
        
    rows = []
    for i in range(0, len(history), 2):
        white = history[i]
        black = history[i+1] if i+1 < len(history) else ""
        rows.append(f"**{i//2 + 1}.** {white} ... {black}")
    
    st.markdown("\n".join(rows))
    st.write("---")
    st.caption("Click a piece, then click the destination.")
    if st.button("New Game"):
        st.session_state.board = chess.Board()
        st.session_state.selected_square = None
        st.rerun()

# --- AI TURN ---
if board.turn == chess.BLACK and not board.is_game_over():
    with st.spinner("Clone is thinking..."):
        time.sleep(0.2) 
        ai_move, score = get_smart_move(board)
        if ai_move:
            board.push(ai_move)
            st.rerun()