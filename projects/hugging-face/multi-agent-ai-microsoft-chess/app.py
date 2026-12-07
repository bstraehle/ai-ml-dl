import asyncio
import logging
import os
import sys
from pathlib import Path

import gradio as gr

from multi_agent import play

LLM_WHITE = "gpt-6-luna"
LLM_BLACK = "claude-haiku-5-5"
REASONING_WHITE = "medium"  # the model's default
REASONING_BLACK = "medium"  # the model's default
MAX_MOVES = 100
CONCURRENCY_LIMIT = 8
# Example game shown before the first run; too large for a Space variable because of the SVG boards
EXAMPLE_OUTPUT = Path(__file__).with_name("example_output.md")

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)


async def invoke(openai_api_key: str, anthropic_api_key: str, num_moves: float = 100):
    """Play a chess game between White (OpenAI GPT-6 Luna) and Black (Anthropic Claude Haiku 5.5), each a
    Strategist agent that proposes moves and a Tactician agent that checks and plays them, built with
    Microsoft Agent Framework, returning each move's analysis, Stockfish commentary, and an SVG board.

    Args:
        openai_api_key: OpenAI API key, used by White.
        anthropic_api_key: Anthropic API key, used by Black.
        num_moves: Number of half-moves to play (1-100).
    """
    if not openai_api_key:
        raise gr.Error("OpenAI API Key is required.")
    if not anthropic_api_key:
        raise gr.Error("Anthropic API Key is required.")
    if not num_moves or not 1 <= num_moves <= MAX_MOVES:
        raise gr.Error(f"Number of Moves must be between 1 and {MAX_MOVES}.")

    result = ""
    try:
        async for move in play(
            openai_api_key, anthropic_api_key, LLM_WHITE, LLM_BLACK, int(num_moves), REASONING_WHITE, REASONING_BLACK
        ):
            result = move + result  # newest move first, so it's easy to follow along
            yield result
    except (asyncio.CancelledError, GeneratorExit):
        # Gradio stops the game when the browser disconnects, e.g. when the tab is closed or reloaded
        logger.warning("Game stopped early because the browser disconnected (%s requested moves)", int(num_moves))
        raise
    except Exception as e:
        logger.exception("Game failed")
        # Agent Framework wraps the provider error in a ChatClientException; show the original message
        raise gr.Error(str(e.__cause__ or e)) from e

    logger.info("Game finished after %s requested moves", int(num_moves))


with gr.Blocks() as demo:
    gr.Markdown("## Multi-Agent AI: Chess")
    gr.Markdown(os.environ.get("DESCRIPTION", ""))

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Row():
                openai_api_key = gr.Textbox(label="OpenAI API Key", type="password", lines=1)
                anthropic_api_key = gr.Textbox(label="Anthropic API Key", type="password", lines=1)
            with gr.Row():
                num_moves = gr.Number(label="Number of Moves", value=100, minimum=1, maximum=MAX_MOVES, precision=0)
            with gr.Row():
                clear_btn = gr.ClearButton(components=[openai_api_key, anthropic_api_key, num_moves])
                submit_btn = gr.Button("Submit", variant="primary")
        with gr.Column(scale=2):
            game = gr.Markdown(label="Game", value=EXAMPLE_OUTPUT.read_text(encoding="utf-8") if EXAMPLE_OUTPUT.exists() else os.environ.get("OUTPUT", ""), line_breaks=True, sanitize_html=False)

    clear_btn.add(game)
    submit_btn.click(fn=invoke, inputs=[openai_api_key, anthropic_api_key, num_moves], outputs=game, concurrency_limit=CONCURRENCY_LIMIT)

if __name__ == "__main__":
    # Gradio 6's bundled SourceSansPro-SemiBold.woff2 is a 55-glyph subset, so
    # semibold text mixes fonts; load the full family from Google Fonts instead.
    theme = gr.themes.Default(
        font=[gr.themes.GoogleFont("Source Sans 3", weights=(400, 600, 700)), "ui-sans-serif", "system-ui", "sans-serif"]
    )
    demo.launch(mcp_server=True, theme=theme)
