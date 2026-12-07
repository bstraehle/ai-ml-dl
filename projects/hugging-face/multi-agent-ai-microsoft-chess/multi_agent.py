from collections.abc import AsyncIterator, Callable
from typing import Annotated

import chess
from agent_framework import Agent, FunctionInvocationConfiguration, tool
from agent_framework.anthropic import AnthropicClient
from agent_framework.openai import OpenAIChatClient
from pydantic import Field

from game import Commentator, Game, color_name

MAX_ATTEMPTS = 3  # per agent and move, if the agent doesn't call propose_move or make_move
MAX_TOOL_ITERATIONS = 15
# Anthropic requires max_tokens and the Anthropic client defaults to 1,024; much higher needs streaming
ANTHROPIC_MAX_TOKENS = 16_000

SHARED = (
    "Each turn you get the current position: the moves so far, the last move, the position in FEN, a board "
    "diagram, your pieces in danger, and the opponent's checks. get_legal_moves() lists the legal moves in standard "
    "algebraic notation (SAN) with tactical notes and warnings, and preview_move(move) shows the opponent's captures "
    "and checks in reply to a candidate move and its tactical warnings: whether it allows checkmate in one or puts "
    "pieces in danger that are worth more than what it captures. Before choosing, check what your opponent threatens "
    "and look for captures, checks, and threats of your own."
)
STRATEGIST_INSTRUCTIONS = (
    "You are the {color} Strategist, a chess Grandmaster playing {color}. " + SHARED + " "
    "Find the best move, then call propose_move(move, reason) with a one-sentence reason. Your Tactician checks the "
    "move for tactical mistakes and plays it."
)
TACTICIAN_INSTRUCTIONS = (
    "You are the {color} Tactician, a chess Grandmaster playing {color}. " + SHARED + " "
    "You get the Strategist's proposed move and its tactical warnings. Play the proposal unless it has warnings; "
    "preferring a different move isn't a reason to change it. If it has warnings, find a better move without "
    "warnings and check it with preview_move(). Then call make_move(move, analysis) with the move and exactly 3 "
    "short points explaining it."
)


def create_tools(game: Game) -> dict:
    def get_legal_moves() -> str:
        return game.legal_moves()

    def preview_move(move: Annotated[str, Field(description="A legal move in SAN, e.g. Nf3.")]) -> str:
        return game.preview(move)

    def propose_move(
        move: Annotated[str, Field(description="A legal move in SAN, e.g. Nf3.")],
        reason: Annotated[str, Field(description="Why it's the best move, in one sentence.")],
    ) -> str:
        return game.propose(move, reason)

    def make_move(
        move: Annotated[str, Field(description="A legal move in SAN, e.g. Nf3.")],
        analysis: Annotated[list[str], Field(description="Exactly 3 short points explaining the move.")],
    ) -> str:
        return game.make_move(move, analysis)

    descriptions = {
        get_legal_moves: "Call this tool to get the legal moves with tactical notes.",
        preview_move: "Call this tool to see the opponent's captures and checks in reply to a candidate move.",
        propose_move: "Call this tool to propose a move to the Tactician.",
        make_move: "Call this tool to make a move with its analysis.",
    }
    return {func.__name__: tool(func, name=func.__name__, description=text) for func, text in descriptions.items()}


async def run_agent(agent: Agent, prompt: str, done: Callable[[], bool], reminder: str) -> bool:
    """Run the agent with a fresh session until done() or MAX_ATTEMPTS, and return done()."""
    session = agent.create_session()  # one per turn, so retries see the turn's earlier attempts
    for _ in range(MAX_ATTEMPTS):
        await agent.run(prompt, session=session)
        if done():
            return True
        prompt = reminder
    return False


async def play(
    openai_api_key: str,
    anthropic_api_key: str,
    llm_white: str,
    llm_black: str,
    num_moves: int,
    reasoning_white: str | None = None,
    reasoning_black: str | None = None,
) -> AsyncIterator[str]:
    """Play num_moves half-moves, yielding each move as Markdown with an SVG board. White uses an OpenAI model and
    Black an Anthropic model. Each side has a Strategist that proposes a move and a Tactician that checks it and
    plays it. Each turn the agents get the current position, so they don't need the conversation history."""
    game = Game()
    tools = create_tools(game)
    configuration = FunctionInvocationConfiguration(max_iterations=MAX_TOOL_ITERATIONS)
    clients = {
        chess.WHITE: (
            OpenAIChatClient(model=llm_white, api_key=openai_api_key, function_invocation_configuration=configuration),
            {"reasoning": {"effort": reasoning_white}} if reasoning_white else {},
        ),
        chess.BLACK: (
            AnthropicClient(model=llm_black, api_key=anthropic_api_key, function_invocation_configuration=configuration),
            {"max_tokens": ANTHROPIC_MAX_TOKENS} | ({"output_config": {"effort": reasoning_black}} if reasoning_black else {}),
        ),
    }
    sides = {}
    for color, (client, options) in clients.items():
        name = color_name(color)
        sides[color] = (
            Agent(client=client, name=f"{name} Strategist", instructions=STRATEGIST_INSTRUCTIONS.format(color=name),
                  tools=[tools["get_legal_moves"], tools["preview_move"], tools["propose_move"]],
                  default_options=options or None),
            Agent(client=client, name=f"{name} Tactician", instructions=TACTICIAN_INSTRUCTIONS.format(color=name),
                  tools=[tools["get_legal_moves"], tools["preview_move"], tools["make_move"]],
                  default_options=options or None),
        )

    async with Commentator(game.board) as commentator:
        for number in range(1, num_moves + 1):
            if game.board.is_game_over():
                break
            strategist, tactician = sides[game.board.turn]
            game.start_turn()
            position = game.position()

            await run_agent(strategist, f"{position}\nPropose your move.", lambda: game.proposal is not None,
                            "You didn't propose a move. Call propose_move(move, reason).")
            if not await run_agent(tactician, f"{position}\n{game.proposal_brief()}\nMake your move.",
                                   lambda: game.last_move is not None,
                                   "You didn't make a move. Call make_move(move, analysis).") and not game.play_proposal():
                raise RuntimeError(f"{tactician.name} didn't make a move after {MAX_ATTEMPTS} attempts.")

            yield game.markdown(number, await commentator.comment())

        if ending := "\n".join(filter(None, [game.board.is_game_over() and game.game_over(), commentator.summary()])):
            yield ending + "\n\n"
