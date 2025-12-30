import random

class Board:
    ROWS = 6
    COLS = 7

    def __init__(self):
        self.grid = []
        for r in range(Board.ROWS):
            row = []
            for c in range(Board.COLS):
                row.append(".")
            self.grid.append(row)

    def display(self):
        for row in self.grid:
            row_string = ""
            for dot in row:
                row_string += dot + " "
            print(row_string.strip())
        print("0 1 2 3 4 5 6\n")

    def drop_piece(self, col, piece):
        if col < 0 or col >= Board.COLS:
            return False
        if self.grid[0][col] != ".":
            return False

        for row in range(Board.ROWS - 1, -1, -1):
            if self.grid[row][col] == ".":
                self.grid[row][col] = piece
                return True
        return False

    def get_valid_columns(self):
        valid = []
        for c in range(Board.COLS):
            if self.grid[0][c] == ".":
                valid.append(c)
        return valid

    def check_winner(self, piece):
        for r in range(Board.ROWS):
            for c in range(Board.COLS - 3):
                if (self.grid[r][c] == piece and
                    self.grid[r][c + 1] == piece and
                    self.grid[r][c + 2] == piece and
                    self.grid[r][c + 3] == piece):
                    return True

        for c in range(Board.COLS):
            for r in range(Board.ROWS - 3):
                if (self.grid[r][c] == piece and
                    self.grid[r + 1][c] == piece and
                    self.grid[r + 2][c] == piece and
                    self.grid[r + 3][c] == piece):
                    return True

        for r in range(Board.ROWS - 3):
            for c in range(Board.COLS - 3):
                if (self.grid[r][c] == piece and
                    self.grid[r + 1][c + 1] == piece and
                    self.grid[r + 2][c + 2] == piece and
                    self.grid[r + 3][c + 3] == piece):
                    return True

        for r in range(3, Board.ROWS):
            for c in range(Board.COLS - 3):
                if (self.grid[r][c] == piece and
                    self.grid[r - 1][c + 1] == piece and
                    self.grid[r - 2][c + 2] == piece and
                    self.grid[r - 3][c + 3] == piece):
                    return True
        return False

    def is_full(self):
        for c in range(Board.COLS):
            if self.grid[0][c] == ".":
                return False
        return True

class Player:
    def __init__(self, name, piece):
        self.name = name
        self.piece = piece

class ConnectFour:
    def __init__(self):
        self.board = Board()

        choice = input("Play against AI? (y/n): ").lower()
        if choice == "y":
            self.players = [Player("Player", "X"), Player("Computer", "O")]
            self.ai_enabled = True
        else:
            self.players = [Player("Player 1", "X"), Player("Player 2", "O")]
            self.ai_enabled = False

        self.current_player_index = 0

    def switch_player(self):
        if self.current_player_index == 0:
            self.current_player_index = 1
        else:
            self.current_player_index = 0

    def ai_move(self, player):
        valid_columns = self.board.get_valid_columns()
        col = random.choice(valid_columns)
        self.board.drop_piece(col, player.piece)
        print(f"{player.name} chooses column {col}")

    def play(self):
        print("\nWelcome to Connect Four!")
        self.board.display()

        while True:
            player = self.players[self.current_player_index]

            if self.ai_enabled and player.name == "Computer":
                self.ai_move(player)
            else:
                move = input(f"{player.name} ({player.piece}), choose a column (0-6): ")  
                if not move.isdigit():
                    print("Invalid input. Enter a number between 0 and 6.\n")
                    continue
                col = int(move)   
                if not self.board.drop_piece(col, player.piece):
                    print("Invalid move. Column full or out of range.\n")
                    continue
            self.board.display()
            if self.board.check_winner(player.piece):
                print(f"{player.name} wins!")
                break
            if self.board.is_full():
                print("It's a draw!")
                break
            self.switch_player()


if __name__ == "__main__":
    game = ConnectFour()
    game.play()
