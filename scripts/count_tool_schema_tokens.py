import inspect
from functools import wraps

from google import genai
from google.genai import types
from tools.enrich_transactions import enrich_transactions
from tools.decline_summary_tool import decline_summary_tool
from tools.get_auth_trans_details import get_auth_trans_details

client = genai.Client()
MODEL = "gemini-2.5-flash-lite"  # match your actual config


def strip_tool_context(fn):
    """ADK injects tool_context: ToolContext at call time -- it is never
    part of what the model actually sees or fills in, so it must not be
    part of the schema we're measuring. types.FunctionDeclaration.from_callable
    has no knowledge of this ADK-specific convention and chokes trying to
    build a JSON schema for it, so we present it with a version of the
    function whose signature has that parameter removed."""
    sig = inspect.signature(fn)
    new_params = [p for name, p in sig.parameters.items() if name != "tool_context"]
    new_sig = sig.replace(parameters=new_params)

    @wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper.__signature__ = new_sig
    return wrapper


for fn in [enrich_transactions, decline_summary_tool, get_auth_trans_details]:
    baseline = client.models.count_tokens(
        model=MODEL,
        contents="x",
    ).total_tokens

    clean_fn = strip_tool_context(fn)
    func_decl = types.FunctionDeclaration.from_callable(client=client, callable=clean_fn)
    tool = types.Tool(function_declarations=[func_decl])

    with_tool = client.models.count_tokens(
        model=MODEL,
        contents="x",
        config=types.CountTokensConfig(tools=[tool]),
    ).total_tokens

    print(fn.__name__, with_tool - baseline)
