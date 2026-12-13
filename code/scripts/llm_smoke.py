"""Manual live check of the configured LLM provider (LLM_PROVIDER, default anthropic).

Run from the repository root:  python code/scripts/llm_smoke.py
Needs the provider's credentials (ANTHROPIC_API_KEY or an `ant auth login` profile; GEMINI_API_KEY for
Gemini). Makes a JSON-object call and a get_request tool round trip on case_01 with AGENT_MODEL, then
prints the replies and this run's usage, including cache read and cache write tokens.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.config import Config  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.llm import usage_summary  # noqa: E402
from agent.messages import ToolResult, ToolResults, UserText  # noqa: E402
from agent.providers import make_client  # noqa: E402
from agent.tools import TOOLS, CaseSession  # noqa: E402

SMOKE_CASE = "case_01"


def main() -> None:
    """Run the smoke calls and print usage."""
    config = Config.from_env()
    client = make_client(config, run_id="smoke")
    model = config.agent_model
    options = {"thinking_level": config.agent_thinking_level, "thinking_budget": config.agent_thinking_budget}
    print(f"provider {config.provider}, model {model}")

    reply = client.generate(model, "Reply with JSON only.", [UserText("Return an object with ok set to true.")],
                            response_schema={"type": "object", "properties": {"ok": {"type": "boolean"}},
                                             "required": ["ok"]}, purpose="smoke-json", **options)
    print("json reply:", reply.parsed, "| from cache:", reply.from_cache)

    session = CaseSession(Dataset(), SMOKE_CASE)
    spec = [{"name": "get_request", "description": TOOLS["get_request"].description,
             "parameters": TOOLS["get_request"].parameters}]
    system = "You answer questions about a marketing request. Use the tool to read it."
    conversation: list = [UserText("What is the budget of this request? Answer in one sentence.")]
    first = client.generate(model, system, conversation, tools=spec, purpose="smoke-tool-call", **options)
    print("function calls:", first.function_calls)
    if not first.function_calls:
        print("model answered without calling the tool:", first.text)
    else:
        conversation.append(first.turn)  # replayed exactly (thinking blocks / thought signatures)
        conversation.append(ToolResults(tuple(ToolResult(c["id"], c["name"], session.call(c["name"], c["args"]))
                                              for c in first.function_calls)))
        final = client.generate(model, system, conversation, tools=spec, purpose="smoke-tool-result", **options)
        print("final text:", final.text)
    total = usage_summary(client.run_dir)["total"]
    print(f"cache read tokens: {total['cached_tokens']}, cache write tokens: {total['cache_write_tokens']}")
    print(json.dumps(usage_summary(client.run_dir), indent=2))


if __name__ == "__main__":
    main()
