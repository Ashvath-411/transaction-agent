"""
formatters/ — deterministic Python rendering of tool output into the
customer-facing reply, replacing the second (formatting) Gemini call for
tools whose output has a known, enumerable shape.

A tool opts in by declaring, in its own module, a static formatter spec:

    enrich_transactions.formatter = "template"
    enrich_transactions.format_response = format_enrich_response

The agent's after_tool_callback (see agents/agent.py) reads that declared
property. "template" -> run format_response(), attach the rendered string as
`display_response`, and set skip_summarization so ADK does NOT make a second
model call. "model" (or undeclared) -> leave the response untouched and let
the model format it (the second call proceeds as before).

The choice is STATIC per tool, never per request — a tool either has a
clean templatable output shape or it doesn't. A per-request choice would
itself be a classification (model) call, reintroducing the very thing this
package removes.

A third "model arranges a pre-built block" mode was prototyped and rejected —
see the "table_arrange (rejected)" note in ARCHITECTURE.md. It was strictly
slower because the model cannot reference a block without re-emitting it
token-by-token, so cost scaled with result size (19.3s vs 1.6s on a 152-row
table). All three tools are "template" today; Dispute's Step-3 reply turn is
the one path that genuinely needs language understanding, and it is handled
as a model call in the pipeline (agents/pipeline.py), not as a tool here.
"""

from formatters.transaction_formatter import format_enrich_response
from formatters.decline_formatter import format_decline_response
from formatters.dispute_formatter import format_dispute_opening

__all__ = [
    "format_enrich_response",
    "format_decline_response",
    "format_dispute_opening",
]
