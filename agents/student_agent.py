"""Goblet Gobblers agent using minimax with alpha-beta pruning"""

import time

import constants

from agents.agent import Agent
from constants import BOARD_SIZE, NUM_SIZES, OBSTACLE, MAX_PLIES, STEP_TIME_LIMIT
from helpers import LINES, get_valid_moves, execute_move, check_winner, copy_state, top_view

from store import register_agent


WIN = 100_000
INF = 1_000_000
TABLE_LIMIT = 40_000
LINE_VALUES = (0, 4, 28, 220, WIN)
PIECE_VALUES = (2, 6, 12)


class SearchTimeout(Exception):
    pass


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

    def evaluate(self, board, reserves, player):
        scores = [0, 0, 0]
        owners, sizes = top_view(board)
        owners = owners.reshape(-1).tolist()
        sizes = sizes.reshape(-1).tolist()

        for line in self.lines:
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
                covered_owner = board[cell // BOARD_SIZE, cell % BOARD_SIZE, smaller_size]
                if covered_owner != 0:
                    if covered_owner != owner:
                        scores[owner] -= 3
                    break

        for side in (1, 2):
            for size in range(NUM_SIZES):
                scores[side] += (size + 1) * int(reserves[side, size])
        return scores[player] - scores[3 - player]

    def is_tactical(self, board):
        top, _ = top_view(board)
        top = top.reshape(-1).tolist()
        for line in self.lines:
            owners = [top[cell] for cell in line]
            if owners.count(1) >= self.win_length - 1:
                return True
            if owners.count(2) >= self.win_length - 1:
                return True
        return False

    def order_moves(self, board, reserves, moves, player, ply, previous=None):
        owners, sizes = top_view(board)
        owners = owners.reshape(-1).tolist()
        sizes = sizes.reshape(-1).tolist()
        cutoff_move = self.cutoff_moves.get(ply)
        opponent = 3 - player

        def move_score(move):
            if move == previous:
                return 1_000_000
            if move == cutoff_move:
                return 100_000

            size = move.size
            dest = move.dest[0] * BOARD_SIZE + move.dest[1]
            src = -1 if move.src is None else move.src[0] * BOARD_SIZE + move.src[1]
            score = self.history_scores.get((player, move), 0)
            score += 4 * self.cell_weights[dest] + size
            if owners[dest] == opponent:
                score += 40 + 8 * sizes[dest]
            elif owners[dest] == player:
                score -= 20

            if src != -1:
                score -= 4 * self.cell_weights[src]
                for smaller_size in range(size - 1, -1, -1):
                    owner = board[src // BOARD_SIZE, src % BOARD_SIZE, smaller_size]
                    if owner != 0:
                        if owner == player:
                            score += 12
                        else:
                            score -= 30
                        break
            return score

        return sorted(moves, key=move_score, reverse=True)

    def search(self, board, reserves, player, depth, alpha, beta, ply, extensions=1):
        self.nodes += 1
        self.check_time()
        opponent = 3 - player
        winner = check_winner(board, opponent)
        if winner != 0:
            value = WIN + MAX_PLIES - ply
            if winner == player:
                return value
            return -value
        if ply >= MAX_PLIES:
            return 0

        moves = list(get_valid_moves(board, reserves, player))
        if not moves:
            if self.allow_moves:
                return -(WIN + MAX_PLIES - ply)
            if not get_valid_moves(board, reserves, opponent):
                return 0
            return -self.search(board, reserves, opponent, max(0, depth - 1),
                                -beta, -alpha, ply + 1, extensions)

        if depth == 0:
            # Look one ply further for threats, at most once along a branch.
            if extensions > 0 and self.is_tactical(board):
                depth = 1
                extensions -= 1
            else:
                return self.evaluate(board, reserves, player)

        key = (board.tobytes(), reserves.tobytes(), player, ply, extensions)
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
        for move in self.order_moves(board, reserves, moves, player, ply, previous):
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)
            value = -self.search(next_board, next_reserves, opponent, depth - 1,
                                 -beta, -alpha, ply + 1, extensions)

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

    def search_root(self, board, reserves, moves, player, depth, ply, previous):
        best_value = -INF
        best_move = previous
        for move in self.order_moves(board, reserves, moves, player, ply, previous):
            self.check_time()
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)
            value = -self.search(next_board, next_reserves, 3 - player, depth - 1,
                                 -INF, -best_value, ply + 1)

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

        self.lines = []
        self.cell_weights = [0] * (BOARD_SIZE * BOARD_SIZE)
        for line in LINES[self.win_length]:
            if any(board[r, c, 0] == OBSTACLE for r, c in line):
                continue
            cells = tuple(r * BOARD_SIZE + c for r, c in line)
            self.lines.append(cells)
            for cell in cells:
                self.cell_weights[cell] += 1

        moves = list(get_valid_moves(board, reserves, player))
        best_move = self.order_moves(board, reserves, moves, player, ply)[0]
        for move in moves:
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)
            if check_winner(next_board, player) == player:
                return move

        try:
            for depth in range(1, MAX_PLIES - ply + 1):
                value, move = self.search_root(board, reserves, moves, player, depth, ply, best_move)
                best_move = move
                self.last_score = value
                self.completed_depth = depth
                if abs(value) >= WIN:
                    break
        except SearchTimeout:
            pass  # Use the move from the last completed depth.
        return best_move
