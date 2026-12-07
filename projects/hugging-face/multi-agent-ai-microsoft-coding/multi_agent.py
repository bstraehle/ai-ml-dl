import asyncio
import base64
import mimetypes
import re
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Annotated

import yfinance as yf
from agent_framework import Agent, ChatContext, ChatMiddleware, Content, FunctionInvocationConfiguration, Message, tool
from agent_framework.anthropic import AnthropicClient
from agent_framework.openai import OpenAIChatClient
from anthropic import AsyncAnthropic
from pydantic import Field

MAX_ROUNDS = 3  # Code Writer -> Code Reviewer rounds before giving up
MAX_TOOL_ITERATIONS = 10
WRITER_MAX_TOKENS = 16_000  # Anthropic requires max_tokens; the Anthropic client defaults to 1,024
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp")
SERVER_TOOL_ID_PREFIX = "srvtoolu_"  # Anthropic's ID prefix for server tool calls and results, e.g. code execution
PYLINT_TIMEOUT = 60  # seconds
# The code runs in the sandbox, so its imports (e.g. matplotlib) needn't be installed where Pylint runs
PYLINT_ARGS = ("--disable=import-error", "--persistent=n", "--score=y")
VERDICT = re.compile(r"VERDICT:\s*(APPROVED|CHANGES REQUESTED)", re.IGNORECASE)

# Shared by both agents so the Writer meets the Reviewer's checklist up front and the Reviewer judges the work
# against what the setup allows
SETUP = (
    "Setup: the Code Writer runs Python with Anthropic's code execution tool, a sandbox without internet access. "
    "Today's date comes from the today() tool and historical stock data from the yf_download() tool, which "
    "downloads it from Yahoo Finance with yfinance outside the sandbox. The Writer saves that data to a file in the "
    "sandbox and the analysis code reads the file; this is the intended way to use real data, not hard-coding. "
    "Pylint isn't installed in the sandbox, so the pylint() tool runs it outside the sandbox on the code passed to it. "
    "Tool calls and their results are shown to the Code Reviewer as evidence of where the data came from and of the "
    "Pylint results."
)
CHECKLIST = (
    "Checklist: 1. The output meets every requirement of the task (data, labels, file names). "
    "2. The code is Pylint-compliant (including a module docstring), readable, and computes results from the "
    "data rather than hard-coding them. 3. Plots are non-empty, correctly labeled, and plausible."
)
WRITER_INSTRUCTIONS = (
    "You are the Code Writer, a Sr. Python Programmer and an expert in writing Pylint-compliant code. "
    f"{SETUP} {CHECKLIST} "
    "Write Python code to solve the task and run it with the code execution tool. Save any figures as PNG files "
    "and copy them to $OUTPUT_DIR in the same command, since only files there are shown to the user and the "
    "Code Reviewer. "
    "Before finishing, pass the final version of the script to pylint() and fix any messages it reports, and check "
    "your work against the checklist, since the Code Reviewer will use it. "
    "If the Code Reviewer requests changes, revise the code, run it again, and summarize what you changed."
)
REVIEWER_INSTRUCTIONS = (
    "You are the Code Reviewer. Review the Code Writer's work on the task against the checklist. "
    f"{SETUP} {CHECKLIST} "
    "Request changes only for problems that make the output wrong or fail the task, not for style preferences, "
    "and never for things the setup rules out, such as live downloads inside the sandbox or further proof of data "
    "provenance beyond the tool calls. Mention minor suggestions, but still approve. Be concise. End with "
    "'VERDICT: APPROVED' if the work is acceptable, or 'VERDICT: CHANGES REQUESTED' followed by the changes the "
    "Writer must make."
)


@tool
def today() -> str:
    """Returns today's date."""
    return str(date.today())


@tool
def yf_download(
    tickers: Annotated[list[str], Field(description='Stock tickers, e.g. ["NVDA", "MSFT"].')],
    start_date: Annotated[str, Field(description="Start date as YYYY-MM-DD.")],
    end_date: Annotated[str, Field(description="End date as YYYY-MM-DD (exclusive).")],
) -> str:
    """Returns historical daily stock data as CSV for the given tickers from start date to end date, using yfinance."""
    data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    return data.to_csv() if not data.empty else "No data found."


@tool
async def pylint(code: Annotated[str, Field(description="The complete Python script to check.")]) -> str:
    """Returns Pylint's messages and score for the given Python script."""
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory, "script.py")
        script.write_text(code, encoding="utf-8")
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "pylint", *PYLINT_ARGS, str(script),
            cwd=directory, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), PYLINT_TIMEOUT)
        except TimeoutError:
            process.kill()
            await process.wait()
            return f"Pylint timed out after {PYLINT_TIMEOUT} seconds."
    return output.decode(errors="replace").strip() or "Pylint returned no output."


def is_code_execution(content: Content) -> bool:
    return (content.call_id or "").startswith(SERVER_TOOL_ID_PREFIX)


def code_execution_markdown(content: Content) -> str | None:
    """Return Markdown for a code execution call or result in Claude's sandbox, or None if there is nothing to show."""
    raw = content.raw_representation
    if content.type == "code_interpreter_tool_call":
        tool_input = raw.input if isinstance(raw.input, dict) else {}
        if raw.name == "bash_code_execution":
            return f"```bash\n{tool_input.get('command', '')}\n```"
        command, path = tool_input.get("command"), tool_input.get("path", "")
        if command == "create":
            language = "python" if path.endswith(".py") else ""
            return f"Create `{path}`\n```{language}\n{tool_input.get('file_text', '')}\n```"
        if command == "str_replace":
            old, new = tool_input.get("old_str", ""), tool_input.get("new_str", "")
            diff = [f"-{line}" for line in old.splitlines()] + [f"+{line}" for line in new.splitlines()]
            return f"Edit `{path}`\n```diff\n" + "\n".join(diff) + "\n```"
        return f"{str(command).capitalize()} `{path}`"
    if content.type == "shell_tool_result":
        logs = "\n".join(
            text
            for output in content.outputs or []
            if output.type == "shell_command_output"
            for text in (output.stdout, output.stderr)
            if text
        ).strip()
    else:
        # Text editor results: only views and errors carry information beyond the call
        result_type = getattr(getattr(raw, "content", None), "type", "")
        if not result_type.endswith(("_view_result", "_error")):
            return None
        logs = "\n".join(item.text or item.message or "" for item in content.items or []).strip()
    return f"```\n{logs}\n```" if logs else None


class PauseReplayAnthropicClient(AnthropicClient):
    """Continues a paused turn (stop_reason pause_turn) the way Anthropic requires: by sending its response back
    unchanged, code execution blocks included, without a new user turn. The stock client only replays text and
    some server tool blocks, and otherwise returns the paused response."""

    def _append_pause_turn_messages_for_anthropic(self, run_options, messages, request_state) -> bool:
        blocks = []
        for message in messages:
            for content in message.contents:
                raw = content.raw_representation
                if not hasattr(raw, "model_dump"):
                    return super()._append_pause_turn_messages_for_anthropic(run_options, messages, request_state)
                blocks.append(raw.model_dump(exclude_none=True))
        if not blocks:
            return False
        run_options["messages"].append({"role": "assistant", "content": blocks})
        return True


class CodeExecutionMiddleware(ChatMiddleware):
    """Keeps the Code Writer in one Anthropic code execution container, so files persist across requests and rounds,
    and passes earlier code execution calls and results back to Claude as text, since the Anthropic client can't
    replay them as native blocks. Calls Anthropic hasn't run yet go back as native calls, so they run. Also records
    whether Anthropic paused the turn."""

    def __init__(self) -> None:
        self.container_id: str | None = None
        self.paused = False

    async def process(self, context: ChatContext, call_next) -> None:
        completed = {
            content.call_id
            for message in context.messages
            for content in message.contents
            if is_code_execution(content) and content.type != "code_interpreter_tool_call"
        }
        context.messages = [self.flatten(message, completed) for message in context.messages]
        if self.container_id:
            context.options = {**(context.options or {}), "container": self.container_id}
        await call_next()
        raw = context.result.raw_representation
        message = raw[-1] if isinstance(raw, list) else raw  # a list if the client continued a paused turn
        if message.container:
            self.container_id = message.container.id
        self.paused = message.stop_reason == "pause_turn"

    @staticmethod
    def flatten(message: Message, completed: set[str]) -> Message:
        if not any(is_code_execution(content) for content in message.contents):
            return message
        contents = []
        for content in message.contents:
            if not is_code_execution(content):
                contents.append(content)
            elif content.type == "code_interpreter_tool_call" and content.call_id not in completed:
                # Anthropic returns code execution calls made alongside a client tool call (e.g. pylint) without
                # running them, and runs them once it gets the tool results; the call ID makes the client send a
                # native server tool call
                raw = content.raw_representation
                contents.append(Content.from_function_call(call_id=content.call_id, name=raw.name, arguments=raw.input))
            elif markdown := code_execution_markdown(content):
                label = "Code execution" if content.type == "code_interpreter_tool_call" else "Result"
                contents.append(Content.from_text(f"{label}:\n{markdown}"))
        return Message(role=message.role, contents=contents, author_name=message.author_name)


async def render_writer(responses, anthropic: AsyncAnthropic) -> tuple[list[str], list[str], dict]:
    """Return the Writer's Markdown sections, the code and output as plain text for the Reviewer, and the images
    it saved to $OUTPUT_DIR (file name -> bytes)."""
    sections, work, images, tool_names = [], [], {}, {}
    for message in (message for response in responses for message in response.messages):
        for content in message.contents:
            if is_code_execution(content):
                markdown = code_execution_markdown(content)
                if content.type == "code_interpreter_tool_call":
                    sections.append(f"**Code Writer** (code execution)\n{markdown}")
                    work.append(f"Code execution:\n{markdown}")
                elif markdown:
                    sections.append(markdown)
                    work.append(f"Output:\n{markdown}")
                for output in content.outputs or []:
                    if output.type == "hosted_file" and output.file_id:
                        metadata = await anthropic.files.retrieve_metadata(output.file_id)
                        if metadata.filename.lower().endswith(IMAGE_EXTENSIONS):
                            images[metadata.filename] = await (await anthropic.files.download(output.file_id)).read()
            elif content.type == "function_call":
                tool_names[content.call_id] = content.name
                # The script passed to pylint() is too long to show inline; the Reviewer still gets it
                arguments = "" if content.name == pylint.name else content.arguments or ""
                sections.append(f"**Code Writer** called `{content.name}({arguments})`")
                work.append(f"Tool call: {content.name}({content.arguments or ''})")
            elif content.type == "function_result":
                result = str(content.result)
                if tool_names.get(content.call_id) == pylint.name:
                    sections.append(f"```\n{result}\n```")
                    work.append(f"Tool result:\n```\n{result}\n```")
                else:
                    work.append(f"Tool result ({len(result.splitlines())} lines):\n{result[:500]}")
            elif content.type == "text" and content.text:
                sections.append(f"**Code Writer**\n{content.text.strip()}")
                work.append(f"Summary:\n{content.text.strip()}")
    return sections, work, images


def markdown_image(filename: str, data: bytes) -> str:
    mime_type = mimetypes.guess_type(filename)[0] or "image/png"
    return f"![{filename}](data:{mime_type};base64,{base64.b64encode(data).decode()})"


async def run_multi_agent(
    anthropic_api_key: str, openai_api_key: str, writer_model: str, reviewer_model: str, task: str
) -> str:
    """Have the Code Writer (Claude) write and run code and the Code Reviewer (GPT) review it, revising until
    approved, and return Markdown with the final images followed by the conversation."""
    anthropic = AsyncAnthropic(api_key=anthropic_api_key)
    code_execution = CodeExecutionMiddleware()
    writer_client = PauseReplayAnthropicClient(
        model=writer_model,
        anthropic_client=anthropic,
        middleware=[code_execution],
        function_invocation_configuration=FunctionInvocationConfiguration(max_iterations=MAX_TOOL_ITERATIONS),
    )
    writer = Agent(
        client=writer_client,
        name="Code Writer",
        instructions=WRITER_INSTRUCTIONS,
        tools=[writer_client.get_code_interpreter_tool(), today, yf_download, pylint],
        # One tool call at a time, so Claude doesn't run a script in parallel with the call that writes it
        default_options={"max_tokens": WRITER_MAX_TOKENS, "allow_multiple_tool_calls": False},
    )
    reviewer = Agent(
        client=OpenAIChatClient(model=reviewer_model, api_key=openai_api_key),
        name="Code Reviewer",
        instructions=REVIEWER_INSTRUCTIONS,
    )
    writer_session, reviewer_session = writer.create_session(), reviewer.create_session()

    images, transcript = {}, []
    writer_prompt = task
    for _ in range(MAX_ROUNDS):
        # the client continues paused turns itself (PauseReplayAnthropicClient); a new "Continue." user turn
        # would lose the paused code execution
        responses = [await writer.run(writer_prompt, session=writer_session)]
        sections, work, round_images = await render_writer(responses, anthropic)
        transcript += sections
        if code_execution.paused:
            transcript.append("*Anthropic paused the Code Writer's turn more often than the client continues it.*")
        images = round_images or images  # show the latest version of the plots

        review_input = "\n\n".join([f"Task: {task}", "Code Writer's work:", *work])
        plots = [Content.from_data(data, mimetypes.guess_type(name)[0] or "image/png", name=name) for name, data in round_images.items()]
        review = await reviewer.run(Message(role="user", contents=[review_input, *plots]), session=reviewer_session)
        transcript.append(f"**Code Reviewer**\n{review.text.strip()}")

        verdict = VERDICT.findall(review.text or "")
        if verdict and verdict[-1].upper() == "APPROVED":
            break
        writer_prompt = f"The Code Reviewer requested changes:\n{review.text}"
    else:
        transcript.append(f"*Stopped after {MAX_ROUNDS} rounds without the Code Reviewer's approval.*")

    return "\n\n".join([*(markdown_image(name, data) for name, data in images.items()), *transcript])
