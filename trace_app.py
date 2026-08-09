"""
trace_app.py — Streamlit process/stats tracer for the HDFC transaction agent.

Standalone. Run with:  streamlit run trace_app.py

Type any query, hit Run, and read the whole turn top-to-bottom: cache status,
RAG intent scoring, parameter extraction, the real tool-selection prompt + token
count, response formatting (template vs model), per-stage latency, and turn
totals. It drives the REAL pipeline (agents.pipeline / agents.agent) — every
number is measured, not estimated.
"""

import asyncio

import streamlit as st

st.set_page_config(page_title="HDFC Agent — Turn Tracer", layout="wide")


# ---------------------------------------------------------------------------
# Windows native-crash workaround (session-open item, closed here)
# ---------------------------------------------------------------------------
# `streamlit run trace_app.py` crashed with a Windows access violation
# (0xC0000005) a few seconds after startup, every time, but ONLY under
# Streamlit -- never under `uvicorn api:app` with the identical venv/models,
# and never via a plain `python -c` script.
#
# ROOT CAUSE (confirmed): the venv's installed torch was 2.13.0+cu126 -- NOT
# torch==2.12.1 that requirements.txt actually pins, an undetected version
# drift. Every crash signature captured via `python -X faulthandler` pointed
# at internals significantly rewritten in Python 3.13 (dataclasses.py,
# typing.py, ntpath.py), hit only when Streamlit -- unlike uvicorn -- does
# things no other part of this app does: runs this script's module-level code
# on multiple ScriptRunner threads concurrently on a session's first connect,
# and periodically mass-introspects every loaded module (streamlit/watcher/
# local_sources_watcher.py's get_module_paths(), called from
# update_watched_modules() to decide what to watch for auto-rerun-on-save).
#
# Confirmed two ways: (a) this exact file against a clean Python 3.12 venv
# with torch==2.12.1+cu126 (matching requirements.txt) -- 10/10 consecutive
# clean launches with a live browser session, including full end-to-end
# pipeline runs; (b) the ACTUAL FIX APPLIED to this project's real venv --
# reinstalling just torch==2.12.1+cu126 (`pip install torch==2.12.1+cu126
# torchvision==0.27.1+cu126 --extra-index-url
# https://download.pytorch.org/whl/cu126`), staying on Python 3.13 -- also
# 10/10 consecutive clean launches. The Python version was never the cause;
# the torch version drift was. 0/10 clean beforehand either way -- every
# attempt crashed within seconds.
#
# The three guards below are real, independently-verified bugs found and
# fixed along the way while root-causing this (each reproduced and confirmed
# via faulthandler before and after), and are kept as defense-in-depth even
# though the version drift was the actual trigger:
#   1. transformers.utils.import_utils._LazyModule.__getattr__ has no guard
#      for dunder-style names -- it falls through to a
#      `name in self._class_to_module` registry lookup (2000+ entries
#      covering every model architecture transformers ships) before raising
#      AttributeError. Streamlit's watcher probing a dunder attribute on a
#      lazy submodule collided with a real registry entry, importing an
#      entirely unrelated model architecture (transformers.models.
#      minicpmv4_6) as a side effect, whose own @dataclass-based config then
#      crashed inside dataclasses.py.
#   2. That same get_module_paths() calls os.path.realpath() on every
#      collected module path -- thousands of them, given this app's
#      dependency tree -- which crashed natively inside ntpath.realpath after
#      enough repeated calls.
#   3. Streamlit's double script-run on first connect raced two threads
#      through the same dataclass-heavy import chain (trace_runner ->
#      google.adk -> fastapi) unprotected (see the import-lock comment
#      below).
# If you're reading this because the crash has returned: check `pip show
# torch` against requirements.txt's pinned version FIRST -- that drift is
# what actually caused it, and is easy to reintroduce via a bare `pip
# install --upgrade torch` or a fresh venv resolving a newer patch release.
def _disable_streamlit_module_path_scanning() -> None:
    import streamlit.watcher.local_sources_watcher as _lsw

    if getattr(_lsw.get_module_paths, "_neutered", False):
        return  # already patched (e.g. a prior Streamlit script rerun)

    def _no_module_paths(module) -> set[str]:
        return set()

    _no_module_paths._neutered = True
    _lsw.get_module_paths = _no_module_paths


_disable_streamlit_module_path_scanning()


@st.cache_resource(show_spinner="Warming RAG + extraction indexes…")
def _warm():
    from rag.warmup import warm_indexes
    warm_indexes()
    return True


_warm()

# Streamlit reliably runs this script's module-level code on TWO ScriptRunner
# threads concurrently on a session's first connect (confirmed via
# `python -X faulthandler`: both threads' captured stacks sit at this exact
# line, one importing trace_runner -> google.adk -> fastapi, the other
# blocked on Python's own per-module import lock one frame up the same
# chain). `_warm()` above is safe from this because @st.cache_resource has
# its own internal mutex; this plain `import trace_runner` has no such
# protection. Python's import lock is per-module and doesn't prevent two
# threads from concurrently executing DIFFERENT modules' top-level code (here:
# concurrent @dataclass processing in fastapi/routing.py, transformers'
# config modules, etc.) which is what actually crashed -- global interpreter
# state in dataclasses.py/typing.py used during class creation isn't safe
# against that level of concurrent import pressure on Python 3.13. Forcing
# this import through our own lock means the second thread blocks here and,
# by the time it acquires the lock, finds trace_runner already fully
# imported and cached (a fast no-op) instead of racing the first thread
# through it.
import threading as _threading_diag
# NOT a plain module-level `Lock()` here: Streamlit re-executes this entire
# script file per thread/rerun (it's exec'd, not import-cached), so a lock
# created directly in this file would just make each thread its own,
# separate Lock object -- zero actual mutual exclusion. Stash it on `st`
# (streamlit itself, already reliably imported once by this point) so every
# rerun of this script, on every thread, shares the exact same Lock instance.
if not hasattr(st, "_trace_app_heavy_import_lock"):
    st._trace_app_heavy_import_lock = _threading_diag.Lock()
with st._trace_app_heavy_import_lock:
    from trace_runner import run_trace  # noqa: E402


def _badge(label: str, ok: bool, ok_text="HIT", bad_text="MISS") -> str:
    color = "#1a7f37" if ok else "#9a6700"
    txt = ok_text if ok else bad_text
    return (f"<span style='background:{color};color:white;padding:2px 8px;"
            f"border-radius:6px;font-size:0.8em'>{label}: {txt}</span>")


def _score_rows(items, score_key):
    return [
        {"#": d["rank"], "intent": d["intent"], score_key: d[score_key],
         "category": d["category"], "example": d["text"]}
        for d in items
    ]


st.title("Transaction Agent - Turn Tracer")
st.caption("One query → the complete real pipeline trace. Nothing here is streamed or estimated.")

query = st.text_input("Query", value="show my dining transactions",
                      placeholder="e.g. show my swiggy and amazon transactions")
run = st.button("▶ Run trace", type="primary")

if run and query.strip():
    with st.spinner("Running the real turn…"):
        trace = asyncio.run(run_trace(query.strip()))

    tot = trace["totals"]
    tm = trace["timings_ms"]

    # ── Turn summary ─────────────────────────────────────────────────────────
    st.subheader("Turn summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model calls", tot["model_calls"])
    c2.metric("Tokens in", tot["tokens_in"])
    c3.metric("Tokens out", tot["tokens_out"])
    c4.metric("Wall clock", f"{tot['wall_clock_ms']:.0f} ms")
    if tot.get("call_breakdown"):
        st.caption("Model-call breakdown: " + " · ".join(
            f"{c['stage']} ({c.get('tokens_in',0)}+{c.get('tokens_out',0)} tok)"
            for c in tot["call_breakdown"]) or "no model calls this turn")
    else:
        st.caption("No model calls this turn — fully short-circuited.")

    st.divider()

    # ── 1. Cache layers ──────────────────────────────────────────────────────
    st.subheader("1 · Cache layers")
    cache = trace["stages"]["cache"]
    if not cache["redis_up"]:
        st.warning("Redis is DOWN — every layer is a forced miss (fault-tolerant fallthrough).")
    l1, l2, l3 = cache["L1_intent"], cache["L2_params"], cache["L3_sql"]
    cols = st.columns(3)
    with cols[0]:
        st.markdown(_badge("L1 intent", l1["hit"]), unsafe_allow_html=True)
        st.caption(l1["note"])
        if l1["cached_value"]:
            st.json(l1["cached_value"], expanded=False)
    with cols[1]:
        st.markdown(_badge("L2 params", l2["hit"]), unsafe_allow_html=True)
        st.caption(l2["note"])
        if l2["cached_value"]:
            st.json(l2["cached_value"], expanded=False)
    with cols[2]:
        if l3 is None:
            st.markdown(_badge("L3 sql", False, bad_text="N/A (no tool ran)"),
                        unsafe_allow_html=True)
        else:
            st.markdown(_badge("L3 sql", l3["hit"]), unsafe_allow_html=True)
            st.caption(l3["note"])

    st.divider()

    # ── 2. RAG intent classification ─────────────────────────────────────────
    st.subheader("2 · RAG intent classification")
    intent = trace["stages"]["intent"]
    th = intent["thresholds"]
    tier_color = {"DIRECT": "🟢", "LLM": "🟡", "CLARIFY": "🔴"}.get(intent["tier"], "⚪")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted intent", intent["intent"])
    c2.metric("Confidence", f"{intent['confidence']:.4f}")
    c3.metric("Margin over runner-up", f"{intent['margin']:.4f}" if intent["margin"] is not None else "—")
    c4.metric("Tier", f"{tier_color} {intent['tier']}")
    st.caption(
        f"Thresholds — DIRECT ≥ {th['DIRECT_>=']}, LLM ≥ {th['LLM_>=']} else CLARIFY. "
        f"Runner-up intent: {intent['runner_up']}. "
        f"Top fused RRF = {intent['top_rrf']} "
        + (f"(short-input floor {th['MIN_MATCH_RRF']} APPLIED → forced CLARIFY)"
           if intent["floor_applied"] else
           f"(match-quality floor {th['MIN_MATCH_RRF']} not triggered)")
    )
    if intent.get("l1_hit"):
        st.info("L1 cache HIT — this scoring breakdown is recomputed for display; "
                "the turn itself reused the cached intent and skipped RAG.")

    st.markdown("**Aggregated RRF score by intent** (what the tier is decided on):")
    st.table([{"intent": k, "rrf_score": v} for k, v in intent["intent_scores"].items()])

    with st.expander("BM25 (lexical) — top matches + raw scores"):
        st.table(_score_rows(intent["bm25"], "score"))
    with st.expander("Dense (bge-small embedding) — top matches + raw scores"):
        st.table(_score_rows(intent["dense"], "score"))
    with st.expander("RRF fusion — final fused ranking"):
        st.table(_score_rows(intent["fused"], "rrf_score"))

    st.divider()

    # ── 3. Parameter extraction ──────────────────────────────────────────────
    st.subheader("3 · Parameter extraction")
    p = trace["stages"]["parameters"]
    if p["source"] == "fast":
        st.success("Fast path fully resolved — **no Gemini call needed.**")
    elif p["source"] == "gemini":
        st.warning("Fast path deferred → **Gemini extraction call made.**")
    else:
        st.info("Extraction did not run to completion (pipeline short-circuited or errored before it).")
    st.caption(f"Fast-path decision: `{p['fast_decision']}` — reason: {p['fast_reason']}")
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Layer 1** (deterministic regex: dates / amounts / type)")
        st.json(p["layer1"] or {}, expanded=True)
    with cols[1]:
        st.markdown("**Layer 2** (embedding: merchant / category / decline_type)")
        st.json(p["layer2"] or {}, expanded=True)
    st.markdown("**Resolved filters:**")
    st.json(p["resolved_filters"] or {}, expanded=False)
    clause_split = p.get("clause_split")
    if clause_split:
        st.markdown("**Multi-clause split (KI-2)** — attempted because the whole-query "
                    "pass found 2+ distinct merchants:")
        outcome = clause_split.get("outcome")
        if outcome == "clauses":
            st.success("Split ACCEPTED — each merchant got its own date/amount scope.")
        else:
            st.warning("Split REJECTED — flat `merchants` path used instead.")

        st.caption(f"Segments (split on top-level 'and', {len(clause_split.get('segments') or [])} found): "
                   + " | ".join(repr(s) for s in (clause_split.get("segments") or [])))

        per_segment = clause_split.get("per_segment")
        if per_segment:
            st.markdown("**Per-segment resolution:**")
            st.table([
                {
                    "segment": ps["segment"],
                    "merchant": (ps["resolved"] or {}).get("merchant") if ps["resolved"] else "— (unresolved)",
                    "start_date": (ps["resolved"] or {}).get("start_date") if ps["resolved"] else "—",
                    "end_date": (ps["resolved"] or {}).get("end_date") if ps["resolved"] else "—",
                    "min_amount": (ps["resolved"] or {}).get("min_amount") if ps["resolved"] else "—",
                    "max_amount": (ps["resolved"] or {}).get("max_amount") if ps["resolved"] else "—",
                }
                for ps in per_segment
            ])

        checks = clause_split.get("checks") or {}
        if checks:
            st.markdown("**Safety checks** (first `False` is why it bailed to the flat path):")
            CHECK_LABELS = {
                "min_two_segments": "Query splits into 2+ segments on top-level 'and', ',' or '&'",
                "all_segments_resolve_one_merchant": "Every segment resolves to exactly one merchant",
                "no_duplicate_merchants": "No merchant repeated across segments",
                "matches_whole_query_merchant_set": "Segment merchants match the whole-query merchant set",
                "filters_genuinely_differ": "Segments carry genuinely different date/amount filters",
                "no_bare_segment": "No segment is completely filter-less (trailing-shared-filter idiom)",
            }
            st.table([
                {"check": CHECK_LABELS.get(name, name), "result": "✅ pass" if ok else "❌ fail"}
                for name, ok in checks.items()
            ])
        if clause_split.get("error"):
            st.error(f"Clause split raised an exception: {clause_split['error']}")

    if p.get("gemini_call"):
        gc = p["gemini_call"]
        if gc.get("error"):
            st.error(f"Gemini extraction reproduction failed: {gc['error']}")
        else:
            st.markdown(f"**Gemini extraction call** — prompt {gc['system_prompt_lines']} lines / "
                        f"{gc['prompt_tokens']} tok · output {gc['output_tokens']} tok · {gc['latency_ms']} ms")
            with st.expander("Literal system prompt sent to Gemini"):
                st.code(gc["system_prompt"])
            with st.expander("Literal JSON response from Gemini"):
                st.code(gc["response_text"], language="json")

    st.divider()

    # ── 4. Tool selection ────────────────────────────────────────────────────
    st.subheader("4 · Tool selection")
    tsel = trace["stages"]["tool_selection"]
    pipe = trace["stages"]["pipeline"]

    if not tsel.get("reached_model"):
        st.error(f"Model NOT called — {tsel.get('note')}")

        if pipe.get("short_circuit_message"):
            st.markdown("**Short-circuit reply (pipeline-authored, no model):**")
            st.info(pipe["short_circuit_message"])

    else:
        # ── Basic model info + token counts ─────────────────────────────────
        c1, c2, c3, c4, c5, c6 = st.columns(6)

        c1.metric(
            "Backend",
            tsel.get("backend", "—").upper()
        )

        c2.metric("Prompt lines", tsel["composed_prompt_lines"])
        c3.metric("System prompt tokens", tsel["composed_prompt_tokens"])
        c4.metric("Tool schema tokens", tsel.get("tool_schema_tokens"))
        c5.metric("Total request tokens", tsel.get("total_request_tokens"))

        c6.metric(
            "Tool selected",
            tsel["tool_selected"] or "— (none)"
        )
        st.caption("Token counts are via the real model client's count_tokens(). "
                   "'System prompt tokens' is text only — the lean single-intent prompt, "
                   "confirm it is ~1–2k, not the old ~13k all-three-prompts value. "
                   "'Tool schema tokens' is the added cost of the 3 tool declarations "
                   "(sent on every call regardless of intent, per agents/agent.py). "
                   "'Total request tokens' is the true request size — prompt + tool schemas.")

        # ── Qwen-specific prompt composition ───────────────────────────────
        if tsel.get("backend") == "qwen" and tsel.get("qwen_prompt_trace"):
            qpt = tsel["qwen_prompt_trace"]

            st.markdown("**Qwen prompt composition:**")

            q1, q2, q3, q4 = st.columns(4)

            q1.metric(
                "Intent section",
                qpt.get("intent_section") or "—"
            )

            q2.metric(
                "Intent confidence",
                "ON" if qpt.get("intent_confidence_module") else "OFF"
            )

            q3.metric(
                "Date normalization",
                "ON" if qpt.get("date_normalization_module") else "OFF"
            )

            q4.metric(
                "Confirmation only",
                "ON" if qpt.get("confirmation_only_module") else "OFF"
            )

        # ── Routing guidance ────────────────────────────────────────────────
        st.markdown("**next_action given to the model (routing_guidance):**")
        st.info(tsel.get("routing_guidance") or "—")

        # ── Tool args chosen by model ──────────────────────────────────────
        if tsel.get("tool_args") is not None:
            st.markdown("**Tool call arguments the model chose:**")
            st.json(tsel["tool_args"], expanded=True)

        # ── Actual composed prompt ─────────────────────────────────────────
        prompt_label = (
            "Full Qwen system prompt"
            if tsel.get("backend") == "qwen"
            else "Full composed system prompt"
        )

        with st.expander(prompt_label, expanded=True):
            st.code(tsel["composed_prompt"])

    st.divider()

    # ── 5. Response formatting ───────────────────────────────────────────────
    st.subheader("5 · Response formatting")
    r = trace["stages"]["response"]
    if r.get("kind") == "template":
        st.success(f"**template** · tool `{r['tool']}` → Python-rendered · **0 second model call**")
        st.caption(r["note"])
    elif r.get("kind") == "model":
        st.warning(f"**model** · tool `{r['tool']}` → second formatting model call "
                   f"{'MADE' if r['second_model_call'] else 'expected'}")
        st.caption(r["note"])
    else:
        st.info("Short-circuit — the reply is the pipeline's own text; no formatting stage.")
    if r.get("display_response"):
        st.markdown("**Final customer-facing reply:**")
        st.markdown(r["display_response"])
    elif r.get("reply"):
        st.markdown("**Final reply:**")
        st.info(r["reply"])

    st.divider()

    # ── 6. Per-stage latency ─────────────────────────────────────────────────
    # Sum every measured stage except the wall-clock aggregate itself.
    stage_timings = {
        k: v for k, v in tm.items()
        if k != "wall_clock_total" and isinstance(v, (int, float))
    }

    running = 0.0
    rows = []

    for stage, ms in stage_timings.items():
        running += ms
        rows.append({
            "stage": stage,
            "ms": round(ms, 1),
            "running_total_ms": round(running, 1),
        })

    st.table(rows)

    wall_clock = tm.get("wall_clock_total", tot["wall_clock_ms"])
    overhead = wall_clock - running

    st.caption(
        f"Sum of measured stages = {running:.0f} ms · "
        f"wall-clock total = {wall_clock:.0f} ms · "
        f"unaccounted overhead = {overhead:.0f} ms"
    )
    st.divider()

    # ── 7. Totals ────────────────────────────────────────────────────────────
    st.subheader("7 · Turn totals")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total model calls", tot["model_calls"])
    c2.metric("Total tokens (in+out)", tot["tokens_total"])
    c3.metric("Total wall clock", f"{tot['wall_clock_ms']:.0f} ms")
    if tot.get("note"):
        st.caption(tot["note"])

    with st.expander("Raw trace JSON"):
        st.json(trace, expanded=False)
