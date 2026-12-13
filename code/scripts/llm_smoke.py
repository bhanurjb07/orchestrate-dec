"""Manual live check of the Gemini transport. Needs GEMINI_API_KEY (env or code/.env).

Run from the repository root:  python code/scripts/llm_smoke.py
Makes two tiny calls to AGENT_MODEL: a JSON-schema reply, and a get_request function-calling round
trip on case_01. Prints the replies and the usage summary for this run.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from google.genai import types  # noqa: E402

from agent.config import Config  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.llm import GeminiClient, usage_summary  # noqa: E402
from agent.tools import TOOLS, CaseSession  # noqa: E402

SMOKE_CASE = "case_01"


def main() -> None:
    """Run the two smoke calls and print usage."""
    config = Config.from_env()
    client = GeminiClient(config, run_id="smoke")
    model = config.agent_model

    reply = client.generate(model, "Reply with JSON only.", ["Return an object with ok set to true."],
                            response_schema={"type": "object", "properties": {"ok": {"type": "boolean"}},
                                             "required": ["ok"]}, purpose="smoke-json")
    print("json reply:", reply.parsed, "| cached:", reply.from_cache)

    session = CaseSession(Dataset(), SMOKE_CASE)
    spec = [{"name": "get_request", "description": TOOLS["get_request"].description,
             "parameters": TOOLS["get_request"].parameters}]
    system = "You answer questions about a marketing request. Use the tool to read it."
    history: list = [types.Content(role="user", parts=[types.Part(text="What is the budget of this request? "
                                                                       "Answer in one sentence.")])]
    first = client.generate(model, system, history, tools=spec, purpose="smoke-tool-call")
    print("function calls:", first.function_calls)
    if not first.function_calls:
        print("model answered without calling the tool:", first.text)
    else:
        history.append(first.content)  # replayed exactly, thought signatures included
        history.append(types.Content(role="user", parts=[
            types.Part(function_response=types.FunctionResponse(
                name=call["name"], id=call["id"], response=session.call(call["name"], call["args"])))
            for call in first.function_calls]))
        final = client.generate(model, system, history, tools=spec, purpose="smoke-tool-result")
        print("final text:", final.text)
    print(json.dumps(usage_summary(client.run_dir), indent=2))


if __name__ == "__main__":
    main()
