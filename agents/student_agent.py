"""Goblet Gobblers agent using minimax with alpha-beta pruning"""

import time

import constants



from agents.agent import Agent
from constants import BOARD_SIZE, NUM_SIZES, OBSTACLE, MAX_PLIES, STEP_TIME_LIMIT
from helpers import LINES, Move

from store import register_agent


WIN = 100_000
INF = 1_000_000
TABLE_LIMIT = 40_000
LINE_VALUES = (0, 4, 28, 220, WIN)
PIECE_VALUES = (2, 6, 12)


class SearchTimeout(Exception):
    pass


class Position:
    """Board and reserves for search, including the pieces under each top piece."""

    def __init__(self, board, reserves, lines, allow_moves):
        self.board = board.reshape(-1).tolist()
        self.reserves = reserves.reshape(-1).tolist()
        self.lines = lines
        self.allow_moves = allow_moves
        self.owners = [0] * (BOARD_SIZE * BOARD_SIZE)
        self.sizes = [-1] * (BOARD_SIZE * BOARD_SIZE)
        for cell in range(len(self.owners)):
            self.update_top(cell)

    def update_top(self, cell):
        offset = NUM_SIZES * cell
        if self.board[offset] == OBSTACLE:
            self.owners[cell] = OBSTACLE
            self.sizes[cell] = -1
            return

        self.owners[cell] = 0
        self.sizes[cell] = -1
        for size in range(NUM_SIZES - 1, -1, -1):
            if self.board[offset + size] != 0:
                self.owners[cell] = self.board[offset + size]
                self.sizes[cell] = size
                break

    def moves(self, player):
        # A move is (source, destination, size). Source -1 means a reserve piece.
        destinations = [[] for _ in range(NUM_SIZES)]
        for dest, top_size in enumerate(self.sizes):
            if self.owners[dest] == OBSTACLE:
                continue
            for size in range(top_size + 1, NUM_SIZES):
                destinations[size].append(dest)

        moves = []
        for size in range(NUM_SIZES):
            if self.reserves[NUM_SIZES * player + size] > 0:
                for dest in destinations[size]:
                    moves.append((-1, dest, size))

        if self.allow_moves:
            for src, owner in enumerate(self.owners):
                if owner == player:
                    size = self.sizes[src]
                    for dest in destinations[size]:
                        moves.append((src, dest, size))
        return moves

    def play(self, move, player):
        src, dest, size = move
        old_top = (self.owners[dest], self.sizes[dest])
        if src == -1:
            self.reserves[NUM_SIZES * player + size] -= 1
        else:
            self.board[NUM_SIZES * src + size] = 0
            self.update_top(src)

        self.board[NUM_SIZES * dest + size] = player
        self.owners[dest] = player
        self.sizes[dest] = size
        return old_top

    def undo(self, move, player, old_top):
        src, dest, size = move
        self.board[NUM_SIZES * dest + size] = 0
        self.owners[dest], self.sizes[dest] = old_top
        if src == -1:
            self.reserves[NUM_SIZES * player + size] += 1
        else:
            self.board[NUM_SIZES * src + size] = player
            self.owners[src] = player
            self.sizes[src] = size

    def winner(self, player_to_move):
        winners = [False, False, False]
        for line in self.lines:
            owner = self.owners[line[0]]
            if owner not in (1, 2):
                continue
            complete = True
            for cell in line:
                if self.owners[cell] != owner:
                    complete = False
                    break
            if complete:
                winners[owner] = True

        # Check the last mover's opponent first, even if both have a line.
        if winners[player_to_move]:
            return player_to_move
        if winners[3 - player_to_move]:
            return 3 - player_to_move
        return 0

    def key(self, player, ply, extensions):
        # Include covered pieces and the clock, since both affect future play.
        return bytes(self.board), bytes(self.reserves), player, ply, extensions


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "Algorithm_00"
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        self.time_budget = 0.8 * STEP_TIME_LIMIT
        self.table = {}
        self.turns = 0
        self.nodes = 0
        self.completed_depth = 0
        self.last_score = 0
        self.cutoff_moves = {}
        self.history_scores = {}

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def evaluate(self, position, player):
        scores = [0, 0, 0]
        owners = position.owners
        sizes = position.sizes

        for line in position.lines:
            counts = [0, 0, 0]
            large_pieces = [0, 0, 0]
            for cell in line:
                owner = owners[cell]
                counts[owner] += 1
                if sizes[cell] == NUM_SIZES - 1:
                    large_pieces[owner] += 1

            for side in (1, 2):
                opponent = 3 - side
                if large_pieces[opponent] > 0:
                    continue
                value = LINE_VALUES[counts[side]]
                if counts[opponent] > 0:
                    value //= 4
                scores[side] += value

        for cell, owner in enumerate(owners):
            if owner not in (1, 2):
                continue
            size = sizes[cell]
            scores[owner] += PIECE_VALUES[size] * self.cell_weights[cell]
            for smaller_size in range(size - 1, -1, -1):
                covered_owner = position.board[NUM_SIZES * cell + smaller_size]
                if covered_owner != 0:
                    if covered_owner != owner:
                        scores[owner] -= 3
                    break

        for side in (1, 2):
            for size in range(NUM_SIZES):
                scores[side] += (size + 1) * position.reserves[NUM_SIZES * side + size]
        return scores[player] - scores[3 - player]

    def is_tactical(self, position):
        for line in position.lines:
            owners = [position.owners[cell] for cell in line]
            if owners.count(1) >= self.win_length - 1:
                return True
            if owners.count(2) >= self.win_length - 1:
                return True
        return False

    def order_moves(self, position, moves, player, ply, previous=None):
        cutoff_move = self.cutoff_moves.get(ply)
        opponent = 3 - player

        def move_score(move):
            if move == previous:
                return 1_000_000
            if move == cutoff_move:
                return 100_000

            src, dest, size = move
            score = self.history_scores.get((player, move), 0)
            score += 4 * self.cell_weights[dest] + size
            if position.owners[dest] == opponent:
                score += 40 + 8 * position.sizes[dest]
            elif position.owners[dest] == player:
                score -= 20

            if src != -1:
                score -= 4 * self.cell_weights[src]
                for smaller_size in range(size - 1, -1, -1):
                    owner = position.board[NUM_SIZES * src + smaller_size]
                    if owner != 0:
                        if owner == player:
                            score += 12
                        else:
                            score -= 30
                        break
            return score

        return sorted(moves, key=move_score, reverse=True)

    def search(self, position, player, depth, alpha, beta, ply, extensions=1):
        self.nodes += 1
        self.check_time()
        opponent = 3 - player
        winner = position.winner(player)
        if winner != 0:
            value = WIN + MAX_PLIES - ply
            if winner == player:
                return value
            return -value
        if ply >= MAX_PLIES:
            return 0

        moves = position.moves(player)
        if not moves:
            if self.allow_moves:
                return -(WIN + MAX_PLIES - ply)
            if not position.moves(opponent):
                return 0
            return -self.search(position, opponent, max(0, depth - 1),
                                -beta, -alpha, ply + 1, extensions)

        if depth == 0:
            # Look one ply further for threats, at most once along a branch.
            if extensions > 0 and self.is_tactical(position):
                depth = 1
                extensions -= 1
            else:
                return self.evaluate(position, player)

        key = position.key(player, ply, extensions)
        entry = self.table.get(key)
        previous = None
        if entry is not None:
            cached_depth, cached_value, bound, previous = entry
            if cached_depth >= depth:
                if bound == "exact":
                    return cached_value
                if bound == "lower":
                    alpha = max(alpha, cached_value)
                else:
                    beta = min(beta, cached_value)
                if alpha >= beta:
                    return cached_value

        start_alpha = alpha
        start_beta = beta
        best_value = -INF
        best_move = moves[0]
        for move in self.order_moves(position, moves, player, ply, previous):
            old_top = position.play(move, player)
            try:
                value = -self.search(position, opponent, depth - 1,
                                     -beta, -alpha, ply + 1, extensions)
            finally:
                position.undo(move, player, old_top)

            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, value)
            if alpha >= beta:
                self.cutoff_moves[ply] = move
                history_key = (player, move)
                old_score = self.history_scores.get(history_key, 0)
                self.history_scores[history_key] = min(10_000, old_score + depth * depth)
                break

        # A pruned search can give a bound rather than an exact score.
        bound = "exact"
        if best_value <= start_alpha:
            bound = "upper"
        elif best_value >= start_beta:
            bound = "lower"
        if len(self.table) < TABLE_LIMIT or key in self.table:
            self.table[key] = (depth, best_value, bound, best_move)
        return best_value

    def search_root(self, position, moves, player, depth, ply, previous):
        best_value = -INF
        best_move = previous
        for move in self.order_moves(position, moves, player, ply, previous):
            self.check_time()
            old_top = position.play(move, player)
            try:
                value = -self.search(position, 3 - player, depth - 1,
                                     -INF, -best_value, ply + 1)
            finally:
                position.undo(move, player, old_top)

            if value > best_value:
                best_value = value
                best_move = move
        return best_value, best_move

    def step(self, board, reserves, player, opponent):
        self.deadline = time.perf_counter() + self.time_budget
        self.nodes = 0
        self.completed_depth = 0
        self.cutoff_moves.clear()
        self.history_scores.clear()
        self.table.clear()
        ply = 2 * self.turns + player - 1
        self.turns += 1

        lines = []
        self.cell_weights = [0] * (BOARD_SIZE * BOARD_SIZE)
        for line in LINES[self.win_length]:
            if any(board[r, c, 0] == OBSTACLE for r, c in line):
                continue
            cells = tuple(r * BOARD_SIZE + c for r, c in line)
            lines.append(cells)
            for cell in cells:
                self.cell_weights[cell] += 1

        position = Position(board, reserves, lines, self.allow_moves)
        moves = position.moves(player)
        best_move = self.order_moves(position, moves, player, ply)[0]
        for move in moves:
            old_top = position.play(move, player)
            winner = position.winner(opponent)
            position.undo(move, player, old_top)
            if winner == player:
                return self.to_move(move)

        try:
            for depth in range(1, MAX_PLIES - ply + 1):
                value, move = self.search_root(position, moves, player, depth, ply, best_move)
                best_move = move
                self.last_score = value
                self.completed_depth = depth
                if abs(value) >= WIN:
                    break
        except SearchTimeout:
            pass  # Use the move from the last completed depth.
        return self.to_move(best_move)

    @staticmethod
    def to_move(move):
        src, dest, size = move
        source = None
        if src != -1:
            source = divmod(src, BOARD_SIZE)
        destination = divmod(dest, BOARD_SIZE)
        return Move(source, destination, size)
