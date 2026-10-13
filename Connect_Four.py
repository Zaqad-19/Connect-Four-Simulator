import copy
from collections import deque
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

MODEL_PATH = "connect4_dqn.pth"
MEMORY_PATH = "connect4_memory.pt"

WIN_SCORE = 100000
SEARCH_DEPTH = 4   
Q_WEIGHT = 8.0


class Board:
    ROWS = 6
    COLS = 7

    def __init__(self):
        self.grid = [["." for _ in range(Board.COLS)] for _ in range(Board.ROWS)]
        self.last_move = None

    def copy(self):
        b = Board()
        b.grid = [row[:] for row in self.grid]
        b.last_move = self.last_move
        return b

    def display(self):
        for row in self.grid:
            print(" ".join(row))
        print("0 1 2 3 4 5 6\n")

    def drop_piece(self, col, piece):
        if not isinstance(col, int) or col < 0 or col >= Board.COLS:
            return False
        if piece not in ("X", "O") or self.grid[0][col] != ".":
            return False

        for row in range(Board.ROWS - 1, -1, -1):
            if self.grid[row][col] == ".":
                self.grid[row][col] = piece
                self.last_move = (row, col)
                return True
        return False

    def get_valid_columns(self):
        return [c for c in range(Board.COLS) if self.grid[0][c] == "."]

    def is_win_move(self, r, c):
        """True if the piece at (r, c) completes four in a row."""
        piece = self.grid[r][c]
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for s in (1, -1):
                rr, cc = r + dr * s, c + dc * s
                while (0 <= rr < Board.ROWS and 0 <= cc < Board.COLS
                       and self.grid[rr][cc] == piece):
                    count += 1
                    rr += dr * s
                    cc += dc * s
            if count >= 4:
                return True
        return False

    def check_winner(self, piece):
        for r in range(Board.ROWS):
            for c in range(Board.COLS - 3):
                if all(self.grid[r][c + i] == piece for i in range(4)):
                    return True
        for r in range(Board.ROWS - 3):
            for c in range(Board.COLS):
                if all(self.grid[r + i][c] == piece for i in range(4)):
                    return True
        for r in range(Board.ROWS - 3):
            for c in range(Board.COLS - 3):
                if all(self.grid[r + i][c + i] == piece for i in range(4)):
                    return True
        for r in range(3, Board.ROWS):
            for c in range(Board.COLS - 3):
                if all(self.grid[r - i][c + i] == piece for i in range(4)):
                    return True
        return False

    def is_full(self):
        return not self.get_valid_columns()

    def to_tensor(self, piece):
        opponent = "O" if piece == "X" else "X"
        tensor = torch.zeros((3, Board.ROWS, Board.COLS), dtype=torch.float32)
        for r in range(Board.ROWS):
            for c in range(Board.COLS):
                value = self.grid[r][c]
                if value == piece:
                    tensor[0, r, c] = 1.0
                elif value == opponent:
                    tensor[1, r, c] = 1.0
                else:
                    tensor[2, r, c] = 1.0
        return tensor.unsqueeze(0)


def _build_windows():
    windows = []
    for r in range(Board.ROWS):
        for c in range(Board.COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r, end_c = r + 3 * dr, c + 3 * dc
                if 0 <= end_r < Board.ROWS and 0 <= end_c < Board.COLS:
                    windows.append([(r + i * dr, c + i * dc) for i in range(4)])
    return windows


WINDOWS = _build_windows()
COLUMN_ORDER = [3, 2, 4, 1, 5, 0, 6]


def heuristic(board, piece):
    """Score the position for `piece`. Counts three-in-a-rows with an open
    fourth cell (threats) for both sides, plus smaller bonuses for twos and
    the centre column."""
    opp = "O" if piece == "X" else "X"
    grid = board.grid
    score = 0
    for window in WINDOWS:
        mine = theirs = 0
        for r, c in window:
            v = grid[r][c]
            if v == piece:
                mine += 1
            elif v == opp:
                theirs += 1
        if mine and theirs:
            continue
        if mine == 3:
            score += 6
        elif mine == 2:
            score += 2
        elif theirs == 3:
            score -= 7
        elif theirs == 2:
            score -= 2
    for r in range(Board.ROWS):
        if grid[r][3] == piece:
            score += 3
        elif grid[r][3] == opp:
            score -= 3
    return score


def negamax(board, depth, alpha, beta, piece):
    """Value of the position for `piece`, who is to move."""
    valid = [c for c in COLUMN_ORDER if board.grid[0][c] == "."]
    if not valid:
        return 0
    if depth == 0:
        return heuristic(board, piece)

    opp = "O" if piece == "X" else "X"
    best = -float("inf")
    for c in valid:
        b = board.copy()
        b.drop_piece(c, piece)
        if b.is_win_move(*b.last_move):
            score = WIN_SCORE + depth 
        else:
            score = -negamax(b, depth - 1, -beta, -alpha, opp)
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def choose_move(board, piece, agent=None, depth=SEARCH_DEPTH):
    """Pick a column. Takes wins, blocks losses and sees threats via search;
    the learned network breaks ties and nudges close decisions."""
    valid = board.get_valid_columns()
    if not valid:
        return None

    opp = "O" if piece == "X" else "X"
    q_values = agent.q_values(board, piece) if agent is not None else None

    best_col, best_score = None, -float("inf")
    for c in valid:
        b = board.copy()
        b.drop_piece(c, piece)
        if b.is_win_move(*b.last_move):
            value = WIN_SCORE + depth
        elif b.is_full():
            value = 0
        else:
            value = -negamax(b, depth - 1, -float("inf"), float("inf"), opp)

        if abs(value) >= WIN_SCORE // 2:
            final = value
        else:
            final = value + random.uniform(0, 0.5)
            if q_values is not None:
                final += Q_WEIGHT * q_values[c]

        if final > best_score:
            best_col, best_score = c, final
    return best_col


def smart_random(board, piece):
    """Take an immediate win, else block an immediate loss, else random."""
    valid = board.get_valid_columns()
    opponent = "O" if piece == "X" else "X"
    for p in (piece, opponent):
        for c in valid:
            test = board.copy()
            test.drop_piece(c, p)
            if test.is_win_move(*test.last_move):
                return c
    return random.choice(valid)


class Connect4Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * Board.ROWS * Board.COLS, 128)
        self.fc2 = nn.Linear(128, Board.COLS)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_valid_cols):
        self.buffer.append((state, action, reward, next_state, done, next_valid_cols))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, model):
        self.model = model
        self.target_model = copy.deepcopy(model)
        self.target_model.eval()
        self.memory = ReplayBuffer(capacity=50000)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.loss_fn = nn.SmoothL1Loss()
        self.gamma = 0.95
        self.training_steps = 0
        self.target_sync_every = 200

    def q_values(self, board, piece):
        with torch.no_grad():
            return self.model(board.to_tensor(piece))[0].tolist()

    def select_action(self, board, piece, epsilon=0.0):
        """Pure-network action (used for self-play training)."""
        valid_cols = board.get_valid_columns()
        if not valid_cols:
            return None

        if random.random() < epsilon:
            return smart_random(board, piece)

        q_values = torch.tensor(self.q_values(board, piece))
        for col in range(Board.COLS):
            if col not in valid_cols:
                q_values[col] = -float("inf")
        return int(torch.argmax(q_values).item())

    def train_step(self, batch_size=64, min_buffer=500):
        if len(self.memory) < max(batch_size, min_buffer):
            return

        batch = self.memory.sample(batch_size)
        states, actions, rewards, next_states, dones, next_valid_cols = zip(*batch)

        states = torch.cat(states, dim=0)
        next_states = torch.cat(next_states, dim=0)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.long)
        dones = torch.tensor(dones, dtype=torch.float32)

        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_model(next_states)
            mask = torch.full((len(batch), Board.COLS), -float("inf"))
            for i, cols in enumerate(next_valid_cols):
                if cols:
                    mask[i, cols] = 0.0
            max_next = (next_q + mask).max(dim=1).values
            max_next[dones.bool()] = 0.0
            target_q = rewards - self.gamma * max_next * (1 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.target_sync_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def learn_from_memory(self, steps=150, batch_size=32):
        """Extra training passes over stored games (used after each game you play)."""
        for _ in range(steps):
            self.train_step(batch_size=batch_size, min_buffer=batch_size)
        self.target_model.load_state_dict(self.model.state_dict())

    def save_all(self):
        torch.save(self.model.state_dict(), MODEL_PATH)
        torch.save(list(self.memory.buffer)[-20000:], MEMORY_PATH)
        print(f"Saved model ({MODEL_PATH}) and {len(self.memory)} stored moves ({MEMORY_PATH}).")

    def load_all(self):
        if os.path.exists(MODEL_PATH):
            try:
                state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
            except TypeError:
                state_dict = torch.load(MODEL_PATH, map_location="cpu")
            self.model.load_state_dict(state_dict)
            self.target_model.load_state_dict(state_dict)
            print(f"Loaded model weights from {MODEL_PATH}")
        else:
            print(f"No saved model found at {MODEL_PATH}. Starting fresh.")

        if os.path.exists(MEMORY_PATH):
            try:
                try:
                    items = torch.load(MEMORY_PATH, map_location="cpu", weights_only=False)
                except TypeError:
                    items = torch.load(MEMORY_PATH, map_location="cpu")
                for item in items:
                    self.memory.buffer.append(item)
                print(f"Loaded {len(self.memory)} stored moves from {MEMORY_PATH}")
            except Exception as e:
                print(f"Could not load memory file ({e}). Continuing without it.")


EMPTY_STATE = torch.zeros((1, 3, Board.ROWS, Board.COLS))


def record_move(agent, state, col, board, piece):
    """Store one move as a transition (from the mover's point of view).
    Call AFTER the piece has been dropped. Returns True if the game ended."""
    opponent = "O" if piece == "X" else "X"
    if board.is_win_move(*board.last_move):
        agent.memory.push(state, col, 1.0, EMPTY_STATE, True, [])
        return True
    if board.is_full():
        agent.memory.push(state, col, 0.0, EMPTY_STATE, True, [])
        return True
    agent.memory.push(state, col, 0.0, board.to_tensor(opponent),
                      False, board.get_valid_columns())
    return False


def train_self_play(agent, episodes=5000, eps_start=1.0, eps_end=0.05):
    wins = {"X": 0, "O": 0, "draw": 0}

    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (episodes * 0.7))
        board = Board()
        piece = "X"

        while True:
            state = board.to_tensor(piece)
            col = agent.select_action(board, piece, epsilon=eps)
            board.drop_piece(col, piece)
            done = record_move(agent, state, col, board, piece)

            if done:
                if board.is_win_move(*board.last_move):
                    wins[piece] += 1
                else:
                    wins["draw"] += 1
            agent.train_step(batch_size=64)
            if done:
                break
            piece = "O" if piece == "X" else "X"

        if (ep + 1) % 500 == 0:
            print(f"Episode {ep + 1}/{episodes}  eps={eps:.2f}  {wins}")
            wins = {"X": 0, "O": 0, "draw": 0}

    agent.save_all()


class Player:
    def __init__(self, name, piece):
        self.name = name
        self.piece = piece


def ask_yes_no(prompt):
    while True:
        choice = input(prompt).strip().lower()
        if choice in ("y", "n"):
            return choice == "y"
        print("Please enter 'y' or 'n'.")


class ConnectFour:
    def __init__(self):
        self.model = Connect4Net()
        self.agent = DQNAgent(self.model)
        self.agent.load_all()

        train = input("Self-play training episodes before playing (0 to skip): ").strip()
        if train.isdigit() and int(train) > 0:
            train_self_play(self.agent, episodes=int(train))

        self.ai_enabled = ask_yes_no("Play against AI? (y/n): ")
        self.human_goes_first = True

    def play_game(self):
        board = Board()

        if self.ai_enabled:
            if self.human_goes_first:
                players = [Player("Player", "X"), Player("Computer", "O")]
            else:
                players = [Player("Computer", "X"), Player("Player", "O")]
            print(f"\n{players[0].name} goes first (X).")
        else:
            players = [Player("Player 1", "X"), Player("Player 2", "O")]

        print("Welcome to Connect Four!  (type 'q' to quit)")
        board.display()
        turn = 0

        while True:
            player = players[turn]
            state = board.to_tensor(player.piece)

            if self.ai_enabled and player.name == "Computer":
                print("Computer is thinking...")
                col = choose_move(board, player.piece, self.agent)
                board.drop_piece(col, player.piece)
                print(f"{player.name} chooses column {col}")
            else:
                move = input(f"{player.name} ({player.piece}), choose a column (0-6): ").strip()
                if move.lower() == "q":
                    return False
                if not move.isdigit():
                    print("Invalid input. Enter a number between 0 and 6.\n")
                    continue
                col = int(move)
                if not board.drop_piece(col, player.piece):
                    print("Invalid move. Column full or out of range.\n")
                    continue

            board.display()

            done = False
            if self.ai_enabled:
                done = record_move(self.agent, state, col, board, player.piece)
                self.agent.train_step(batch_size=32, min_buffer=32)

            if board.is_win_move(*board.last_move):
                print(f"{player.name} wins!")
                break
            if board.is_full():
                print("It's a draw!")
                break
            turn = 1 - turn

        if self.ai_enabled:
            print("Learning from this game...")
            self.agent.learn_from_memory(steps=150)
            self.agent.save_all()
        return True

    def run(self):
        try:
            while True:
                finished = self.play_game()
                if not finished:
                    break
                self.human_goes_first = not self.human_goes_first
                if not ask_yes_no("Play again? (y/n): "):
                    break
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
        finally:
            if self.ai_enabled:
                self.agent.save_all()


if __name__ == "__main__":
    ConnectFour().run()
