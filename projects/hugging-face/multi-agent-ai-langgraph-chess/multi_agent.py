import operator
from collections.abc import AsyncIterator, Callable
from typing import Annotated, TypedDict

import chess
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from game import Commentator, Game, color_name

MAX_ATTEMPTS = 3  # per agent and move, if the agent doesn't call propose_move or make_move
AGENT_RECURSION_LIMIT = 30  # model and tool steps per attempt
ANTHROPIC_MAX_TOKENS = 16_000  # Anthropic requires max_tokens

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

NODES = {
    chess.WHITE: ("white_strategist", "white_tactician"),
    chess.BLACK: ("black_strategist", "black_tactician"),
}


class GameState(TypedDict):
    moves: Annotated[list[str], operator.add]  # Markdown per move


def create_tools(game: Game) -> dict:
    @tool
    def get_legal_moves() -> str:
        """Returns the legal moves in standard algebraic notation (SAN) with tactical notes."""
        return game.legal_moves()

    @tool
    def preview_move(move: str) -> str:
        """Shows the opponent's captures and checks in reply to a candidate move. The input must be one legal move in
        SAN, e.g. Nf3."""
        return game.preview(move)

    @tool
    def propose_move(move: str, reason: str) -> str:
        """Proposes a move to the Tactician. The input must be one legal move in SAN, e.g. Nf3, and why it's the best
        move, in one sentence."""
        return game.propose(move, reason)

    @tool
    def make_move(move: str, analysis: list[str]) -> str:
        """Makes a move. The input must be one legal move in SAN, e.g. Nf3, and exactly 3 short points explaining
        it."""
        return game.make_move(move, analysis)

    return {t.name: t for t in (get_legal_moves, preview_move, propose_move, make_move)}


async def run_agent(agent, prompt: str, done: Callable[[], bool], reminder: str) -> bool:
    """Run the agent until done() or MAX_ATTEMPTS, and return done(). Each turn starts fresh with the current
    position, so the agent doesn't need the conversation history."""
    messages = [{"role": "user", "content": prompt}]
    for _ in range(MAX_ATTEMPTS):
        result = await agent.ainvoke({"messages": messages}, {"recursion_limit": AGENT_RECURSION_LIMIT})
        if done():
            return True
        messages = [*result["messages"], {"role": "user", "content": reminder}]
    return False


def create_graph(
    game: Game,
    commentator: Commentator,
    openai_api_key: str,
    anthropic_api_key: str,
    llm_white: str,
    llm_black: str,
    num_moves: int,
    reasoning_white: str | None = None,
    reasoning_black: str | None = None,
):
    tools = create_tools(game)
    llms = {
        chess.WHITE: ChatOpenAI(
            model=llm_white,
            api_key=openai_api_key,
            use_responses_api=True,
            reasoning={"effort": reasoning_white} if reasoning_white else None,
        ),
        chess.BLACK: ChatAnthropic(
            model=llm_black,
            api_key=anthropic_api_key,
            max_tokens=ANTHROPIC_MAX_TOKENS,
            output_config={"effort": reasoning_black} if reasoning_black else None,
        ),
    }
    agents = {}
    for color, llm in llms.items():
        name = color_name(color)
        agents[color] = (
            create_agent(llm, tools=[tools["get_legal_moves"], tools["preview_move"], tools["propose_move"]],
                         system_prompt=STRATEGIST_INSTRUCTIONS.format(color=name)),
            create_agent(llm, tools=[tools["get_legal_moves"], tools["preview_move"], tools["make_move"]],
                         system_prompt=TACTICIAN_INSTRUCTIONS.format(color=name)),
        )

    def strategist_node(color: chess.Color):
        async def node(state: GameState) -> dict:
            game.start_turn()
            await run_agent(agents[color][0], f"{game.position()}\nPropose your move.", lambda: game.proposal is not None,
                            "You didn't propose a move. Call propose_move(move, reason).")
            return {}

        return node

    def tactician_node(color: chess.Color):
        async def node(state: GameState) -> dict:
            if not await run_agent(agents[color][1], f"{game.position()}\n{game.proposal_brief()}\nMake your move.",
                                   lambda: game.last_move is not None,
                                   "You didn't make a move. Call make_move(move, analysis).") and not game.play_proposal():
                raise RuntimeError(f"{color_name(color)} Tactician didn't make a move after {MAX_ATTEMPTS} attempts.")
            return {"moves": [game.markdown(len(state["moves"]) + 1, await commentator.comment())]}

        return node

    def next_turn(state: GameState) -> str:
        if len(state["moves"]) >= num_moves or game.board.is_game_over():
            return END
        return NODES[game.board.turn][0]

    graph = StateGraph(GameState)
    for color, (strategist, tactician) in NODES.items():
        graph.add_node(strategist, strategist_node(color))
        graph.add_node(tactician, tactician_node(color))
        graph.add_edge(strategist, tactician)
        graph.add_conditional_edges(tactician, next_turn, [NODES[chess.WHITE][0], NODES[chess.BLACK][0], END])
    graph.add_edge(START, NODES[chess.WHITE][0])
    return graph.compile()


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
    plays it."""
    game = Game()
    async with Commentator(game.board) as commentator:
        graph = create_graph(game, commentator, openai_api_key, anthropic_api_key, llm_white, llm_black, num_moves,
                             reasoning_white, reasoning_black)
        config = {"recursion_limit": 2 * num_moves + 5}  # two nodes per move
        async for update in graph.astream({"moves": []}, config, stream_mode="updates"):
            for node_update in update.values():
                if moves := "".join((node_update or {}).get("moves", [])):
                    yield moves

        if ending := "\n".join(filter(None, [game.board.is_game_over() and game.game_over(), commentator.summary()])):
            yield ending + "\n\n"
