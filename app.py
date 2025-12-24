import streamlit as st
import chess
import chess.svg
import torch
import torch.nn as nn
import random
import os
import time
import base64

# --- 1. DEFINE THE BRAIN ---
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

# --- 2. LOAD YOUR BRAIN ---
@st.cache_resource
def load_brain():
    if os.path.exists("my_brain.pt"):
        model = ChessNet()
        try:
            model.load_state_dict(torch.load("my_brain.pt", map_location=torch.device('cpu')))
            model.eval()
            return model
        except:
            pass
    return None

model = load_brain()

# --- 3. HELPER: BOARD TO TENSOR ---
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

# --- 4. AI LOGIC ---
# --- IMPROVED AI LOGIC (Minimax - Depth 2) ---
def get_ai_move(board):
    if model is None:
        return random.choice(list(board.legal_moves)), "Random"
    
    best_move = None
    # We set this very low so any real move is better
    best_value = -float('inf')
    
    # 1. Look at every move WE can make
    for move in board.legal_moves:
        board.push(move)
        
        # 2. Now look at the opponent's BEST response (Minimax)
        # We assume the opponent plays perfectly against us
        opponent_best_score = float('inf')
        
        if board.is_game_over():
             # If this move wins the game, do it immediately!
             score = 1000 
        else:
            # Check opponent's replies
            for reply in board.legal_moves:
                board.push(reply)
                
                # Evaluate the resulting board
                tensor = board_to_tensor(board.fen())
                val = model(tensor).item()
                
                # If it's Black's turn, we want low scores. White wants high.
                # We normalize it so "Higher is Always Better for AI"
                if board.turn == chess.BLACK:
                    val = -val
                
                # Opponent picks the move that is WORST for us (Lowest value)
                if val < opponent_best_score:
                    opponent_best_score = val
                    
                board.pop()
            
            score = opponent_best_score

        # 3. We pick the move that leaves us with the BEST "Worst Case Scenario"
        if score > best_value:
            best_value = score
            best_move = move
            
        board.pop()
        
    return best_move, f"Depth 2 | Score: {best_value:.3f}"

# --- 5. RENDER BOARD SVG ---
def render_svg(board):
    """Renders the board as an SVG image string"""
    svg = chess.svg.board(board=board, size=400)
    # Convert to base64 to display in Streamlit
    b64 = base64.b64encode(svg.encode('utf-8')).decode("utf-8")
    return f'<img src="data:image/svg+xml;base64,{b64}" width="400" height="400"/>'

# --- 6. THE UI ---
st.title("♟️ TycoTal's Clone (Robust Mode)")

if 'board' not in st.session_state:
    st.session_state.board = chess.Board()

board = st.session_state.board

# Display Status
if model is None:
    st.warning("⚠️ 'my_brain.pt' not found. AI is playing Random moves.")
else:
    st.success("🧠 Clone Brain Active.")

# 1. SHOW THE BOARD
st.markdown(render_svg(board), unsafe_allow_html=True)

# 2. USER MOVE INPUT
# We use a simple form so hitting 'Enter' submits the move
with st.form(key='move_form', clear_on_submit=True):
    # Text input for move (e.g., "e2e4")
    move_str = st.text_input("Enter your move (e.g., e2e4, Nf3):")
    submit_button = st.form_submit_button(label='Make Move')

if submit_button and move_str:
    try:
        # Try to parse as SAN (Standard Notation: Nf3) or UCI (e2e4)
        try:
            move = board.parse_san(move_str)
        except:
            move = board.parse_uci(move_str)
            
        if move in board.legal_moves:
            board.push(move)
            st.rerun() # Refresh immediately
        else:
            st.error(f"Illegal move: {move_str}")
    except:
        st.error(f"Invalid format: {move_str}. Try 'e2e4' or 'Nf3'.")

# 3. AI MOVE LOGIC
if board.turn == chess.BLACK and not board.is_game_over():
    with st.spinner("Clone is thinking..."):
        time.sleep(0.5)
        ai_move, reason = get_ai_move(board)
        if ai_move:
            board.push(ai_move)
            st.info(f"AI played: {ai_move} ({reason})")
            st.rerun()

# 4. GAME OVER
if board.is_game_over():
    st.balloons()
    st.write(f"Game Over! Result: {board.result()}")
    if st.button("New Game"):
        st.session_state.board = chess.Board()
        st.rerun()