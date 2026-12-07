"""Chess game state, tactical notes for the players, and Stockfish commentary for viewers."""
import html
import logging
import math
import shutil
import threading
from collections import Counter
from typing import NamedTuple

import chess
import chess.engine
import chess.svg

BOARD_SIZE = 450
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
ENGINE_PATHS = ("stockfish", "/usr/games/stockfish")  # Debian's stockfish package installs to /usr/games
ENGINE_LIMIT = chess.engine.Limit(depth=14)
MATE_SCORE = 10_000  # centipawns
# Percentage points of winning chances lost by the move, as on Lichess, so a slower win in a won position isn't a blunder
LABELS = ((30, "blunder", "blunders"), (20, "mistake", "mistakes"), (10, "inaccuracy", "inaccuracies"))

logger = logging.getLogger(__name__)


def color_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def describe(board: chess.Board, square: chess.Square) -> str:
    return f"{chess.piece_name(board.piece_type_at(square))} on {chess.SQUARE_NAMES[square]}"


def pieces_in_danger(board: chess.Board, color: chess.Color) -> dict[chess.Square, str]:
    """Return the pieces of color (other than the king) that are attacked and undefended or attacked by a cheaper
    piece, with a description."""
    danger = {}
    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not color, square)
        if not attackers:
            continue
        cheapest = min(attackers, key=lambda attacker: VALUES[board.piece_type_at(attacker)])
        defended = bool(board.attackers(color, square))
        if not defended or VALUES[board.piece_type_at(cheapest)] < VALUES[piece.piece_type]:
            danger[square] = (
                f"{describe(board, square)} (attacked by {describe(board, cheapest)}, "
                f"{'defended' if defended else 'undefended'})"
            )
    return danger


def gives_mate(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate


class Proposal(NamedTuple):
    san: str
    reason: str
    warnings: list[str]


class Game:
    def __init__(self):
        # Agents can call several tools at once; python-chess's san() and push() change the live board, so all
        # board access goes through this lock and read-only tools work on a copy.
        self.lock = threading.RLock()
        self.board = chess.Board()
        self.last_move: chess.Move | None = None
        self.last_move_san = ""  # with the move number, e.g. 9...Nf6
        self.proposal: Proposal | None = None  # the Strategist's move
        self.analysis: list[str] = []  # the Tactician's points about the move it played
        self.fallback = False  # whether the Strategist's proposal was played because the Tactician didn't move

    def start_turn(self) -> None:
        self.last_move, self.proposal, self.analysis, self.fallback = None, None, [], False

    def play_proposal(self) -> bool:
        """Play the Strategist's proposal when the Tactician didn't make a move, and return whether there was one."""
        if self.proposal is None or self.last_move is not None:
            return False
        logger.warning("The Tactician didn't make a move; playing the Strategist's proposal %s", self.proposal.san)
        self.make_move(self.proposal.san, [self.proposal.reason])
        self.fallback = True
        return True

    def parse(self, move: str) -> chess.Move | None:
        """Return the legal move for SAN or UCI input, or None if it's invalid or illegal."""
        with self.lock:
            for parse in (self.board.parse_san, self.board.parse_uci):
                try:
                    parsed = parse(move.strip())
                except ValueError:
                    continue
                # "--" and "0000" parse as the null move, which passes the turn: not a legal chess move
                return parsed if parsed else None
            return None

    def warnings(self, move: chess.Move) -> list[str]:
        """Return tactical warnings for a legal move: it allows checkmate in one, or it puts pieces in danger that are
        worth more than what it captures."""
        board, mover = self.board, self.board.turn
        after_board = board.copy(stack=False)
        after_board.push(move)
        if after_board.is_game_over():
            return []
        warnings = []
        if mates := [after_board.san(reply) for reply in after_board.legal_moves if gives_mate(after_board, reply)]:
            warnings.append(f"allows checkmate with {', '.join(mates)}")
        captured = VALUES[chess.PAWN] if board.is_en_passant(move) else VALUES.get(board.piece_type_at(move.to_square), 0)
        before = pieces_in_danger(board, mover)
        new = {
            square: text for square, text in pieces_in_danger(after_board, mover).items()
            if square == move.to_square or square not in before
        }
        if new and sum(VALUES[after_board.piece_type_at(square)] for square in new) > captured:
            warnings.append("puts the " + "; ".join(new.values()) + " in danger")
        return warnings

    def move_notes(self, move: chess.Move) -> str:
        """Return the move in SAN with what it captures and threatens, and its tactical warnings."""
        board = self.board
        notes = []
        if board.is_en_passant(move):
            notes.append("captures pawn")
        elif board.is_capture(move):
            notes.append(f"captures {chess.piece_name(board.piece_type_at(move.to_square))}")
        after_board = board.copy(stack=False)
        after_board.push(move)
        if after_board.is_checkmate():
            notes.append("checkmate")
        elif after_board.is_stalemate():
            notes.append("stalemate, a draw")
        elif after_board.is_check():
            notes.append("check")
        notes += [f"warning: {warning}" for warning in self.warnings(move)]
        san = board.san(move)
        return f"{san} ({'; '.join(notes)})" if notes else san

    def legal_moves(self) -> str:
        return "Legal moves in SAN, with tactical notes:\n" + "\n".join(
            f"- {self.move_notes(move)}" for move in self.board.legal_moves
        )

    def threats(self, board: chess.Board) -> list[str]:
        """Describe the dangers for the side to move: its pieces in danger and the opponent's checks."""
        color = board.turn
        danger = list(pieces_in_danger(board, color).values())
        lines = [f"Your pieces in danger: {'; '.join(danger) if danger else 'none'}"]
        if not board.is_check():
            opponent = board.copy(stack=False)
            opponent.push(chess.Move.null())
            checks = [opponent.san(move) for move in opponent.legal_moves if opponent.gives_check(move)]
            lines.append(f"{color_name(not color)}'s checks if it were their move: {', '.join(checks) or 'none'}")
        return lines

    @staticmethod
    def diagram(board: chess.Board) -> str:
        rows = str(board).splitlines()
        return "\n".join(f"{8 - rank} {row}" for rank, row in enumerate(rows)) + "\n  a b c d e f g h"

    def position(self) -> str:
        """Describe the current position for the player to move."""
        color = color_name(self.board.turn)
        return "\n".join([
            f"Moves so far: {chess.Board().variation_san(self.board.move_stack) or 'none'}",
            f"Last move: {self.last_move_san or 'none, you make the first move'}",
            f"Position (FEN): {self.board.fen()}",
            f"Board (uppercase = White, lowercase = Black, . = empty square):\n{self.diagram(self.board)}",
            *self.threats(self.board),
            f"You play {color} and it's your move." + (" You are in check." if self.board.is_check() else ""),
        ])

    def preview(self, move: str) -> str:
        """Describe the position after a candidate move and the opponent's captures and checks in reply."""
        with self.lock:
            return self._preview(move)

    def _preview(self, move: str) -> str:
        parsed = self.parse(move)
        if parsed is None:
            return f"Illegal move {move!r}. Call get_legal_moves() and pick one of those."
        board = self.board.copy(stack=False)
        san, mover = board.san(parsed), board.turn
        board.push(parsed)
        lines = [f"After {san}:", f"Position (FEN): {board.fen()}", f"Board:\n{self.diagram(board)}"]
        if board.is_checkmate():
            return "\n".join([*lines, "This move is checkmate."])
        if board.is_stalemate():
            return "\n".join([*lines, "This move is stalemate, a draw."])
        captures = [
            f"{board.san(reply)} (takes {chess.piece_name(board.piece_type_at(reply.to_square) or chess.PAWN)})"
            for reply in board.legal_moves if board.is_capture(reply)
        ]
        checks = [board.san(reply) for reply in board.legal_moves if board.gives_check(reply)]
        danger = list(pieces_in_danger(board, mover).values())
        return "\n".join([
            *lines,
            f"{color_name(not mover)}'s replies that capture: {', '.join(captures) or 'none'}",
            f"{color_name(not mover)}'s replies that give check: {', '.join(checks) or 'none'}",
            f"Your pieces in danger after the move: {'; '.join(danger) or 'none'}",
            f"Tactical warnings for {san}: {'; '.join(self.warnings(parsed)) or 'none'}",
        ])

    def propose(self, move: str, reason: str) -> str:
        with self.lock:
            return self._propose(move, reason)

    def _propose(self, move: str, reason: str) -> str:
        parsed = self.parse(move)
        if parsed is None:
            return f"Illegal move {move!r}. Call get_legal_moves() and pick one of those."
        self.proposal = Proposal(self.board.san(parsed), reason.strip(), self.warnings(parsed))
        return f"Proposed {self.proposal.san}."

    def proposal_brief(self) -> str:
        """Describe the Strategist's proposal and its tactical warnings for the Tactician."""
        if self.proposal is None:
            return "The Strategist didn't propose a move, so choose one yourself."
        return (
            f"The Strategist proposes {self.proposal.san}: {self.proposal.reason}\n"
            f"Tactical warnings for {self.proposal.san}: {'; '.join(self.proposal.warnings) or 'none'}"
        )

    def make_move(self, move: str, analysis: list[str]) -> str:
        with self.lock:
            return self._make_move(move, analysis)

    def _make_move(self, move: str, analysis: list[str]) -> str:
        if self.last_move is not None:
            return "You already made your move this turn."
        parsed = self.parse(move)
        if parsed is None:
            return f"Illegal move {move!r}. Call get_legal_moves() and pick one of those."
        san = self.board.san(parsed)
        if self.proposal and san != self.proposal.san and not self.proposal.warnings:
            # The Tactician only overrides proposals that lose material or allow checkmate, not ones it merely dislikes
            logger.info("Refused the Tactician's %s instead of the Strategist's %s without warnings", san, self.proposal.san)
            return (
                f"The Strategist's proposal {self.proposal.san} has no tactical warnings, so play it: call "
                f"make_move({self.proposal.san!r}, analysis) with points explaining {self.proposal.san}."
            )
        number = f"{self.board.fullmove_number}{'.' if self.board.turn == chess.WHITE else '...'}"
        self.last_move_san = number + san
        self.board.push(parsed)
        self.last_move = parsed
        self.analysis = [point.strip().lstrip("-*• ").strip() for point in analysis if point.strip()]
        return f"Played {self.last_move_san}."

    def markdown(self, number: int, comment: str) -> str:
        """Return the move as an HTML block in the Markdown output: the board on the left and, on the right, the
        analysis, how the move was chosen, and the commentary. On narrow screens the analysis wraps below the board.
        The block is on one line, since a blank line would end it."""
        move, color = self.last_move, color_name(not self.board.turn)
        piece = self.board.piece_at(move.to_square)
        played = self.last_move_san.split(".")[-1]
        if self.fallback:
            review = f"The {color} Tactician didn't make a move, so the {color} Strategist's proposal {played} was played."
        elif self.proposal is None:
            review = f"The {color} Tactician chose {played} without a proposal."
        elif self.proposal.san == played:
            review = f"The {color} Strategist proposed {played} and the {color} Tactician approved it."
        else:
            review = f"The {color} Strategist proposed {self.proposal.san}; the {color} Tactician played {played} instead."
        points = "".join(f"<li>{html.escape(point)}</li>" for point in self.analysis[:3])
        details = "".join(filter(None, [
            f"<strong>Player {color}, Move {number}</strong><br>",
            f"<strong>Analysis:</strong> {self.last_move_san} {piece.unicode_symbol()}",
            f"<ul>{points}</ul>" if points else "",
            f"<em>{review}</em><br>",
            f"<em>{html.escape(comment)}</em>" if comment else "",
        ]))
        return (
            '<div style="display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start; margin-bottom: 1rem;">'
            f'<div style="flex: 0 0 auto;">{self.svg().replace(chr(10), "")}</div>'
            f'<div style="flex: 1 1 16rem;">{details}</div>'
            "</div>\n\n"
        )

    def svg(self) -> str:
        move = self.last_move
        return chess.svg.board(
            self.board,
            arrows=[(move.from_square, move.to_square)] if move else [],
            fill={move.from_square: "gray"} if move else {},
            size=BOARD_SIZE,
        )

    def game_over(self) -> str:
        outcome = self.board.outcome()
        return f"**Game over:** {self.board.result()} ({outcome.termination.name.replace('_', ' ').lower()})"


def winning_chances(centipawns: int) -> float:
    """Return the winning chances in percent for a score, using Lichess's formula."""
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * centipawns)) - 1)


def format_score(score: chess.engine.Score) -> str:
    """Format a score from White's point of view, e.g. +0.35 or White mates in 3."""
    mate = score.mate()
    if mate is None:
        return f"{score.score() / 100:+.2f}"
    return "checkmate" if mate == 0 else f"{'White' if mate > 0 else 'Black'} mates in {abs(mate)}"


class Commentator:
    """Stockfish evaluations of each move, for viewers only; the players never see them. Without Stockfish
    installed, there's no commentary."""

    def __init__(self, board: chess.Board):
        self.board = board
        self.engine: chess.engine.UciProtocol | None = None
        self.previous: chess.engine.InfoDict | None = None
        self.labels = {chess.WHITE: Counter(), chess.BLACK: Counter()}

    async def __aenter__(self) -> "Commentator":
        if path := next(filter(None, map(shutil.which, ENGINE_PATHS)), None):
            _, self.engine = await chess.engine.popen_uci(path)
            await self.engine.configure({"Threads": 1, "Hash": 16})
            self.previous = await self.engine.analyse(self.board, ENGINE_LIMIT)
        return self

    async def __aexit__(self, *_) -> None:
        if self.engine:
            await self.engine.quit()

    async def comment(self) -> str:
        """Evaluate the move just played: the new score and, if the move lost ground, how much and the best move."""
        if not self.engine:
            return ""
        mover, move = not self.board.turn, self.board.peek()
        info = await self.engine.analyse(self.board, ENGINE_LIMIT)
        before = winning_chances(self.previous["score"].pov(mover).score(mate_score=MATE_SCORE))
        after = winning_chances(info["score"].pov(mover).score(mate_score=MATE_SCORE))
        best = (self.previous.get("pv") or [None])[0]
        text = f"Stockfish: {format_score(info['score'].white())}"
        label = next((name for threshold, name, _ in LABELS if before - after >= threshold), None)
        if label and best and best != move:
            self.labels[mover][label] += 1
            board = self.board.copy()
            board.pop()
            text += f" ({label}; best was {board.san(best)})"
        self.previous = info
        return text

    def summary(self) -> str:
        if not self.engine:
            return ""
        counts = "; ".join(
            f"{color_name(color)}: "
            + ", ".join(f"{(n := self.labels[color][name])} {name if n == 1 else plural}" for _, name, plural in reversed(LABELS))
            for color in (chess.WHITE, chess.BLACK)
        )
        return f"*Stockfish: {counts}*"
