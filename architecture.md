# HDFC Transaction Agent

**Project Intern — Agentic AI Payments, BSG Credit Cards**

---

## Background

HDFC Bank is India's largest private-sector bank by assets and market capitalization, and one of the top 10 most valuable banks globally after its merger with parent HDFC Ltd. It also leads the Indian credit card market: roughly 22% share of outstanding active cards and close to 29.5% of total monthly credit card spend. Credit-card transaction support (inquiries, declines, disputes) is therefore a high-volume, high-priority workflow, and one the bank is actively investing in modernizing with Gen AI and ML — the context this project sits in.

---

## Part 1 — Project Context, Problem Statement & Architecture

## 1. Project Context

This project focuses on the design and optimization of the **HDFC Transaction Agent**, a conversational banking assistant for credit-card transaction-related queries. The work was undertaken within **Agentic AI Payments, Business Solutions Group, Credit Cards**, with the objective of making the agent's existing architecture more efficient, reliable, and scalable in how it handles natural-language customer requests.

The assistant is designed around three major customer-facing capabilities:

- **Transaction Inquiry** — retrieving and filtering a customer's transactions based on parameters such as merchant, date, amount, and category.
- **Declined Transaction Analysis** — retrieving declined transactions and explaining decline-related information.
- **Transaction Dispute Assistance** — helping customers identify and initiate the appropriate dispute flow for a transaction.

The central engineering challenge was not simply to make an LLM answer these questions. It was to determine **which parts of the workflow genuinely require language-model reasoning and which parts can be handled more efficiently through retrieval, deterministic logic, specialized models, and existing backend tools**.

This led to the redesign work explored throughout this report: rather than sending every customer request through one large prompt containing the rules for every possible banking flow, the system is being restructured so that the problem is progressively narrowed down — using deterministic and retrieval-based mechanisms — before the LLM is ever invoked, and so that when the LLM is invoked, it is doing the one job it is genuinely needed for: **selecting and calling the correct tool, guided by an intent-specific prompt rather than an unnecessarily broad instruction set.**

---

## 2. The Original Problem

The HDFC Transaction Agent's architecture, prior to this redesign work, is built around a **single, monolithic system prompt of roughly 13,000 tokens**, sent to the model on every turn regardless of what the customer actually asked.

That prompt contains the rules and instructions required for all three intents — transaction inquiry, decline analysis, and dispute handling — simultaneously. It includes tool-calling rules, response-formatting requirements, business logic for each intent, parameter interpretation, and security/injection-resistance instructions, all in one context, on every call.

This creates several problems when considered from the perspective of a production banking assistant:

### 2.1 Cost and Latency

A customer asking:

> "Show my Swiggy spends last month."

would still send the model the instructions and business rules for decline analysis and dispute handling, even though neither is relevant to the request.

With a high volume of banking queries, repeatedly sending this unnecessary context increases token consumption and therefore increases both **LLM cost and request latency**.

### 2.2 Lack of Deterministic Control

Natural-language requests contain information that needs to be extracted and interpreted consistently:

- dates such as "last month", "22 June", or "from 5th to yesterday"
- merchants such as "Swiggy"
- amounts
- transaction categories
- exclusions
- references to transactions already shown to the customer

Leaving every one of these decisions inside a single general-purpose LLM generation makes it difficult to guarantee consistent behaviour.

For a banking assistant, an incorrect date range, merchant interpretation, or transaction selection is not merely a conversational issue — it can directly affect the correctness of the information presented to the customer.

### 2.3 Limited Inspectability

When intent detection, parameter extraction, transaction selection, tool calling, and response generation are all handled within one large model interaction, diagnosing an error becomes difficult.

If the final answer is wrong, it is unclear whether the failure originated from:

- understanding the customer's intent,
- extracting the parameters,
- identifying the intended transaction,
- selecting the appropriate tool,
- or generating the final response.

The redesign introduces explicit stages so that these decisions can be **tested, measured, and improved independently** — without changing what the agent is fundamentally responsible for.

---

## 3. Architecture Philosophy

The redesign is built around one governing question:

> **Does this query actually need an LLM call — and if it does, how little should that call be asked to figure out?**

The system does not assume that every part of a conversational banking workflow requires a large language model. Instead, each part of the request is progressively handled by the most appropriate mechanism:

- **Deterministic rules** for decisions that can be reliably expressed as business logic.
- **RAG / retrieval** for intent classification.
- **A deterministic-first extraction chain — regex, embeddings, and a specialized span-extraction model, in that order** — for structured parameter extraction, with an LLM fallback only when none of the three can confidently resolve the query.
- **SQL / backend logic** for transaction retrieval and resolution.
- **The LLM** for the parts of the workflow that genuinely require it: resolving a parameter-extraction fallback when the deterministic layers are not confident, and — in every resolved turn — **selecting which tool to call and invoking it.**

The goal is therefore not to remove the LLM from the loop. It is to **reduce the amount of work the LLM has to perform, and to guide the one decision it still makes with everything the pipeline has already resolved.**

This is an important distinction that shapes the rest of the architecture: the deterministic pipeline does not pick the tool on the model's behalf, and it does not restrict which tool schemas the model can see — all three tools (`enrich_transactions`, `decline_summary_tool`, `get_auth_trans_details`) are registered on the agent statically and are present in every call, regardless of intent. What the pipeline actually narrows is the *prompt*: RAG's intent classification determines which one of three intent-specific prompt sections is appended to the base prompt, and that section, together with the already-extracted parameters, is what steers the model toward the one correct tool out of the three it can always see. The LLM performs the real tool-selection decision on every turn — it is simply doing so with a prompt that has already told it, in plain language, what this turn is about and what's already known.

This separation provides two important benefits:

1. **Cost and latency reduction** — irrelevant intent-specific prompt content and unnecessary model calls are removed from the common path, even though the tool schemas themselves are constant.
2. **Greater control and reliability** — decisions that can be made deterministically are moved outside the LLM and can be tested independently, while the decision that genuinely needs judgment (tool selection, given a clearly-scoped prompt) stays with the LLM, where it belongs.

---

## 4. Full Pipeline Walkthrough

Every customer turn enters a deterministic preprocessing stage before the LLM is invoked for tool selection. The architecture is best understood as four stages: deterministic pre-processing, prompt/context construction, LLM tool-selection and invocation, and deterministic execution/formatting.

```mermaid
flowchart TD
    A["Customer Query"] --> B["Entry / Session State"]
    B --> C

    subgraph PRE["Deterministic Pre-processing"]
        direction TB
        C["Cancel / Reset Check"] --> D["RAG Intent Classification"]
        D --> E["Confidence / Clarify Check"]
        E --> F["Parameter Extraction — deterministic fast path"]
        F -. "fast path not confident" .-> F2["Parameter-Extraction LLM Fallback"]
        F2 --> G["Conversation / Transaction<br/>State Resolution"]
        F --> G
        G --> H["Business-Rule Validation &<br/>Next-Action Preparation"]
    end

    H --> PC

    subgraph PC["Prompt Construction"]
        direction TB
        P1["Lean Base Prompt"]
        P2["RAG-Selected Intent Prompt"]
        P3["Extracted Parameters"]
        P4["All 3 Tool Schemas<br/>(always present)"]
    end

    PC --> LLM

    subgraph LLM["LLM Tool Selection + Call"]
        direction TB
        L1["Select Tool"]
        L2["Construct Arguments"]
        L1 --> L2
    end

    LLM --> T

    subgraph T["Backend Tool Execution"]
        direction TB
        T1["Transaction Tool"]
        T2["Decline Tool"]
        T3["Dispute Tool"]
    end

    T --> RF["Deterministic Result /<br/>Response Formatting"]
    RF --> R["Customer Response"]

    E -. "low confidence" .-> R
    C -. "cancel / reset" .-> R

    style LLM stroke:#000,stroke-width:2px
    style PRE stroke:#000,stroke-width:1px
    style PC stroke:#000,stroke-width:1px
    style T stroke:#000,stroke-width:1px
```

**Reading the diagram.** A query first passes through the **deterministic pre-processing** stage — nothing here is an LLM call. It checks for a cancel/reset phrase, classifies intent via RAG, and — if intent confidence is too low — short-circuits straight to a clarification reply without going any further. Otherwise it moves into parameter extraction, which is attempted first through a **deterministic fast path**: this means the system tries cheap, non-LLM extraction — regex/normalization for dates and amounts, embeddings for matching merchant and category names, and a specialized fine-tuned span-extraction model for whatever those leave unresolved — before ever considering a model call, and only escalates to an actual **parameter-extraction LLM fallback** call when that fast path cannot confidently resolve the query's dates, merchants, amounts, or categories. Either way, the resolved parameters then feed into conversation/transaction-state resolution and business-rule validation, which decides what the "next action" for this turn actually is.

That resolved state feeds the **prompt construction** stage, which assembles: a lean base prompt, the one RAG-selected intent-specific prompt section (not the full 13k-token instruction set for all three intents), and the already-extracted parameters. **All three tool schemas are attached to every call, unconditionally** — the agent registers `enrich_transactions`, `decline_summary_tool`, and `get_auth_trans_details` statically, and nothing in the pipeline restricts which of them the model can see. What actually narrows the model's behavior is the intent-specific prompt section, not a smaller tool surface.

The **LLM tool-selection** stage (outlined in bold) is where the model is genuinely doing work: given all three tool schemas and a prompt that has already told it which intent this turn is, it is the one making the real decision of which tool to call and what arguments to call it with — this is not predetermined by the pipeline, and it is not enforced by hiding the other two tools. Once it invokes a tool, the **backend tool execution** stage runs the actual banking operation (transaction lookup, decline lookup, or dispute lookup) deterministically against the backend, and the result is passed through a deterministic Python formatter rather than a second LLM call — so a resolved turn never needs the model twice just to phrase its own tool's output.

### Stage 1 — Deterministic Pre-processing

This stage reduces the natural-language request into structured, machine-readable information before the LLM is ever asked to make a tool-selection decision. The steps are:

1. **Cancel check** — Cancel/reset phrases such as "never mind" or "start over" are handled immediately, no LLM call, no RAG call.

2. **Intent detection** — A RAG-based classifier determines whether the request is transaction inquiry, a declined-transaction question, dispute assistance, or out-of-scope.

3. **Clarification check** — If classifier confidence is below the defined threshold, the system asks the customer to rephrase instead of continuing through the rest of the pipeline. No parameters are extracted and no LLM is called on this path.

4. **Parameter extraction** — The system extracts structured information: dates, merchants, amounts, categories, excluded merchants, excluded categories, and decline types. This stage uses a **deterministic fast path** — meaning it first tries inexpensive, non-LLM mechanisms in sequence (regex/normalization for dates and amounts, then embeddings for merchant/category matching, then a specialized fine-tuned span-extraction model for whatever residue is left) — and only calls an LLM for parameter extraction when the customer's phrasing is too varied or ambiguous for those mechanisms to resolve confidently. This LLM fallback, when it fires, is a distinct, conditional call — separate from the main tool-selection call described below.

5. **Conversation and transaction resolution** — References to earlier context are resolved before the final LLM interaction. For example, if the customer says "the second one," the system determines which previously displayed transaction that refers to.

6. **Intent-specific business logic** — The pipeline applies the business rules required for the particular intent, including validation, defaults, and state transitions, and prepares the `next_action` that will inform (but not dictate) the model's tool choice.

The key principle is that this stage performs everything that does **not** need to be delegated to a general-purpose LLM — so that whatever reaches the LLM afterward is already as narrow and well-formed as it can be.

### Stage 2 — Prompt and Tool-Schema Construction

Once the request has been narrowed, the system assembles what the LLM will actually see:

- the **lean base prompt** (general assistant behaviour, not the full rule set),
- the **RAG-selected intent-specific prompt** — only the section relevant to the resolved intent, not the instructions for every possible intent,
- the **structured, already-extracted parameters** and the pipeline's `next_action`,
- and the **schema of the tool** relevant to the resolved intent — name, parameter types, and a description, generated directly from that tool's Python function signature and docstring, not written separately for the prompt.

This is where the original ~13k-token monolithic context is decomposed: instead of the model receiving the complete instructions for transaction inquiry, declines, disputes, and every associated rule and tool on every request, it receives only the slice relevant to the current customer request — including, importantly, a narrower set of *callable tools*, not just narrower instructions.

### Stage 3 — LLM Tool Selection and Invocation

This is where the LLM is actually used, and its role is specifically **tool orchestration** — not free-form reasoning over the full banking domain. Given the narrowed prompt and that tool's schema, its job is to:

1. interpret the already-processed request in context,
2. **decide whether and how to call the tool it's been given** — this decision is the LLM's, not the pipeline's,
3. construct the appropriate tool arguments,
4. invoke the tool,
5. and, once the tool returns, produce the customer-facing response according to the provided instructions.

The important distinction to hold onto: **the deterministic pipeline does not replace the LLM's tool-selection role. It narrows the problem — fewer candidate tools, less irrelevant instruction text, already-extracted parameters — so that the LLM has significantly less unnecessary context and a much smaller decision to make, while still being the component that actually makes it.**

After the tool executes, the result is passed through a deterministic Python formatter rather than requiring a second LLM call simply to phrase a structured tool response — so a fully resolved turn needs, at most, the one parameter-extraction fallback call (Stage 1, conditional) plus the one tool-selection call (Stage 3), and never a third call just for formatting.

---

## 5. Model-Call Strategy

The redesigned pipeline does not treat every customer turn identically, and it is worth being precise about how many LLM calls a given turn can actually cost — because there are two structurally different calls involved, and only one of them fires on every resolved turn.

| Pipeline outcome | LLM calls |
|---|---:|
| Cancel / reset request | **0** |
| Low-confidence intent requiring clarification | **0** |
| Resolved, parameters fully extracted by the deterministic fast path | **1** — the tool-selection call only |
| Resolved, but the fast path could not confidently extract parameters | **2** — a conditional parameter-extraction fallback call, then the tool-selection call |

The parameter-extraction fallback is genuinely conditional: it only fires when the deterministic fast path (regex/normalization, embeddings, and the specialized span-extraction model, in sequence) cannot confidently account for the query. The tool-selection call, by contrast, is the one call that every resolved turn needs — it is where the LLM decides which of the restricted set of tools to invoke and calls it. In both cases, response formatting is handled deterministically afterward, so neither path incurs a further call just to phrase the tool's output.

This distinction matters when evaluating cost. The objective is **not simply to minimize the number of LLM calls at any cost** — some requests genuinely need the parameter-extraction fallback, and every resolved request genuinely needs the LLM to choose and invoke a tool. The objective is that:

> **An LLM call is made only when it provides meaningful value — to resolve genuinely ambiguous parameter extraction, or to select and invoke the correct tool from an already-narrowed set of options — while deterministic and specialized components handle everything else outside the general-purpose model.**

---

## 6. What the Redesign Is Intended to Achieve

The architecture is designed around four practical goals:

### Cost

Reduce the amount of unnecessary prompt context sent to the LLM, including which tool schema it's given, and avoid model calls for requests that can be resolved without one.

### Latency

Reduce unnecessary model processing and keep deterministic operations such as filtering, extraction, state handling, and transaction resolution outside the LLM wherever practical.

### Reliability

Move business-critical decisions that can be expressed deterministically into testable components instead of relying entirely on probabilistic generation, while keeping the LLM responsible for the one decision — tool selection given a narrowed context — that genuinely needs it.

### Scalability

Create a modular architecture where individual components can be evaluated and improved independently — for example, improving the intent classifier or span extractor without redesigning the entire conversational system, and without changing what the LLM is being asked to decide.

The broader principle is simple:

> **Do we really need an LLM call for this query? And when we do, how small a decision can we make it responsible for?**

If a decision doesn't need the LLM, the system should not make one for it. If it does — as tool selection genuinely does — the system should hand the LLM the smallest, most targeted version of that decision possible.

---

## Part 2 — Infrastructure, Retrieval, and Extraction Layers

## 7. Infrastructure

**Data layer.** Postgres holds five tables. Row counts, verified directly against the live database:

| Table | Rows |
|---|---:|
| `successful_transactions` | 1,328 |
| `authentication_declines` | 276 |
| `authorization_declines` | 276 |
| `merchant_details` | 53 |
| `decline_code_mapping` | 13 |

`merchant_details` is the static reference table the parameter extractor and dispute flow both resolve against; `decline_code_mapping` translates raw decline codes into the customer-facing reason strings used by `decline_summary_tool`.

**Caching.** Three Redis layers, all keyed on normalized inputs, all degrading silently to a cache miss — never a hard failure — if Redis is unreachable:

- **L1** caches intent classification results, 24-hour TTL. `CLARIFY` results are deliberately excluded from the cache, so a low-confidence query gets a fresh classification if the customer rephrases rather than being locked into the same clarify loop.
- **L2** caches parameter extraction per (query, intent) pair, 1-hour TTL. Safe to cache this long because the extraction backend runs at temperature 0 and is deterministic for a fixed input.
- **L3** caches SQL tool results, 5-minute TTL, with `merchant_details` getting a longer effective lifetime since it is static.

**Orchestration.** Built on Google's Agent Development Kit (ADK). The tool-selection model call reads a dynamically composed instruction — the lean base prompt plus advisory `CURRENT TURN DATA` written by the deterministic pre-pipeline. Response rendering runs through an `after_tool_callback` that reads each tool's declared formatter mode and sets `skip_summarization=True`, which is what keeps a resolved turn to one model call for tool selection rather than two.

**The three tools**, one per intent, wired one-to-one in code:

- **`enrich_transactions`** (inquire) — queries `successful_transactions` with resolved filters. An `is_specific_query` flag distinguishes a real filter (return everything that matched) from an open-ended request (cap display at 15 rows). A `clauses` argument handles genuinely multi-merchant queries where each merchant carries its own date/amount scope, rendering one labeled section per merchant plus a combined total rather than merging or silently dropping a filter.
- **`decline_summary_tool`** (decline) — queries both decline tables in list mode (date/merchant/amount only, the default) or detail mode (full reason and recommendation, enabled once the customer has narrowed to exactly one declined transaction).
- **`get_auth_trans_details`** (dispute) — enriches a merchant against the static reference table and always returns the official dispute-form URL, whether or not merchant enrichment succeeds. A customer can always file a dispute; missing enrichment data never withholds that URL.

All three tools return a `status` field that the base prompt requires the model to check before formatting a response, so a validation or system error is relayed to the customer as plain text rather than being dressed up as transaction data.

Every tool is read-only over Postgres, and the base prompt hard-forbids calling more than one SQL tool per turn. Combined with the static one-tool-per-intent mapping, this keeps the surface area a single turn can affect small and auditable.

---

## 8. RAG Intent Classification

Intent is classified through a deterministic, zero-LLM hybrid retrieval architecture, not a model call. For every customer query, two independent retrieval operations run in parallel — BM25 lexical retrieval and dense semantic retrieval — each returning its top 10 candidates from a labelled intent corpus. The two ranked result sets are fused with Reciprocal Rank Fusion (RRF, K=60), the top 5 fused examples are retained, and their RRF scores are aggregated by intent to produce a confidence score and a routing decision.

```mermaid
flowchart TD
    A["Customer Query"] --> B1["BM25 Retrieval<br/>Top 10"]
    A --> B2["Dense Retrieval<br/>Top 10"]
    B1 --> C["Reciprocal Rank Fusion<br/>RRF K=60"]
    B2 --> C
    C --> D["Top 5 Fused Examples"]
    D --> E["Aggregate RRF Scores by Intent"]
    E --> F["Confidence Calculation"]
    F --> G1["DIRECT"]
    F --> G2["LLM"]
    F --> G3["CLARIFY"]

    style A stroke:#000,stroke-width:1px
    style C stroke:#000,stroke-width:1px
    style F stroke:#000,stroke-width:2px
```

BM25 provides strong lexical matching for explicit terminology, merchant names, and spelling variants; dense retrieval provides semantic matching for paraphrases and queries that express the same intent in different vocabulary. Both indexes are persisted (BM25 and Chroma), so the intent engine runs with zero LLM calls and zero network dependency.

**Confidence-gated routing.** Every prediction is placed into one of three tiers rather than being acted on unconditionally: **DIRECT** (retrieval evidence strong enough to route immediately), **LLM** (intermediate confidence — the predicted intent is passed to the downstream model along with confidence context), and **CLARIFY** (confidence too low to trust — the system asks the customer to rephrase rather than risk a wrong-feature route).

**Evaluation.** 520 queries, balanced 25% per intent (inquire / decline / dispute / out-of-scope), independently constructed and never used in training or tuning of the classifier. The corpus is deliberately adversarial: typos, single-word queries, Hinglish, voice-transcript style, implicit requests, and run-on conversational input, chosen specifically to stress-test the classifier rather than represent average traffic.

| Metric | Result |
|---|---:|
| Raw top-intent accuracy (all 520) | 85.96% (447/520) |
| DIRECT-tier accuracy | 98.69% (151/153) |
| DIRECT + LLM (confidently routable) accuracy | 96.23% (332/345) |
| Actionable wrong-feature misroute rate | 2.50% (13/520) |
| Out-of-scope safe-handling rate | 98.46% (128/130) |
| Median steady-state latency | 18.24 ms |
| P95 steady-state latency | 62.96 ms |

Raw accuracy alone understates the system, because production never blindly acts on a raw top-1 guess. Of the 73 raw misclassifications, 60 are intercepted by CLARIFY and never reach a wrong tool — they cost the customer a rephrase prompt, not a wrong action. Only 13 of 520 queries (2.50%) result in an actionable misroute. That 2.50% figure, not the 85.96% raw number, is the correct measure of how often this stage sends a customer to the wrong banking feature.

**By intent:** inquire is strongest at 92.31% (120/130), followed by decline at 86.92% (113/130) and out-of-scope at 84.62% raw (98.46% once gating is applied). Dispute is weakest at 80.00% (104/130). The dominant confusion pair is dispute misclassified as inquire (16 of 520 cases) — "what is this charge" and "I didn't make this charge" share almost identical vocabulary (transaction, merchant, amount) and differ only in the customer's intended action, a distinction the retrieval corpus currently under-represents with contrastive examples.

**By query style, strongest to weakest:** slang (97.22%), voice-transcript style (96.43%), full sentence (94.44%), question (93.75%), run-on conversational (93.75%), formal (87.50%), short fragment (82.22%), single word (82.14%), typo (76.00%), implicit (75.00%), Hinglish (72.50%). Hinglish, implicit requests, and typo-heavy phrasing are the system's genuine next-improvement targets — not corpus size, but targeted contrastive and multilingual coverage.

**Scope of this evaluation.** This measures standalone RAG intent classification only — no parameter extraction, tool selection, or execution is in scope. An LLM-tier RAG error can still be corrected downstream by tool selection; a correct RAG call can still be undone by extraction or tool-selection errors later. This number is the first-stage router's accuracy, not a claim about end-to-end agent accuracy.

---

## 9. Deterministic Parameter Extraction

Parameter extraction turns a customer's sentence into a structured filter object — dates, merchant, category, amounts, transaction type — that the SQL tools run on directly. The extractor runs three non-LLM layers in sequence (regex/deterministic rules, embeddings, and a fine-tuned span-extraction model), and only escalates to a full model call when genuine residue remains after all three.

**Live evaluation, 195 cases** (`tests/test_param_extraction.py --detailed`):

| Metric | Result |
|---|---:|
| Overall accuracy | 86.67% (169/195) |

**By field type:**

| Field type | Accuracy |
|---|---:|
| Transaction type | 100% (10/10) |
| Dates | 95.51% (85/89) |
| Multi-clause | 90.32% (28/31) |
| Amounts | 89.47% (34/38) |
| Merchants | 89.8% (44/49) |
| Decline type | 81.25% (13/16) |
| Categories | 80.95% (17/21) |
| Negation | 71.43% (15/21) |

**By resolution path:** the deterministic fast path (Layers 1–3, zero model calls) resolves 130 of 195 queries (66.67%) at **96.92% accuracy**. The 61 queries (31.28%) that require a model-fallback call resolve at **70.49% accuracy**. The fast path is not just cheaper — it is materially more reliable than the fallback whenever it fires, which is the core evidence for the deterministic-first design: routing a query away from the model isn't a compromise made for cost reasons alone, it produces a better answer.

---

## 10. DistilBERT Span Extractor

A fine-tuned `distilbert-base-uncased` token-classification model trained to tag `MERCHANT`, `CATEGORY`, `AMOUNT`, `DATE`, `DECLINE_TYPE`, `EXCLUDE_MERCHANT`, and `EXCLUDE_CATEGORY` spans — Layer 3 of the fast-path extractor, called on whatever residue Layers 1 and 2 leave behind.

**Training:** 22,185 train / 3,915 dev examples (85/15 split), 15 epochs, RTX 3050 6GB, batch size 16, learning rate 5e-5.

**Three separate evaluations, three different questions, all real and all sourced:**

| Evaluation | Examples | Gold spans | F1 | Exact match |
|---|---:|---:|---:|---:|
| Dev split (same-distribution) | 3,915 | 4,976 | **100%** | 100% |
| Realistic queries — v4 (230 examples) | 230 | 370 | **80.57%** | 70.87% |
| Realistic queries — v1-fixed (60 examples) | 60 | 94 | **77.08%** | 66.67% |
| Adversarial OOD | 1,000 | 1,985 | **40.15%** | 21.8% |

The dev-split 100% is a real, verified result — but it measures whether the model memorized its training distribution, not whether it generalizes. The two realistic-query evaluations, built specifically to sit between "training distribution" and "adversarial stress test" — plain, grammatically correct customer phrasing with no negation stacking or deliberately garbled constructions — put genuine generalization at **77–81% F1**. The adversarial OOD set shows the floor under stress conditions at 40.15%. All three numbers describe the same model; they answer different questions, and the 77–81% range is the number that should be quoted as the model's realistic production-traffic performance, not the dev-split 100%.

**Per-label, realistic evaluation (v4, 230 examples):**

| Label | F1 |
|---|---:|
| DATE | 88.04% |
| AMOUNT | 83.33% |
| EXCLUDE_CATEGORY | 82.35% |
| EXCLUDE_MERCHANT | 81.40% |
| MERCHANT | 80.99% |
| CATEGORY | 67.57% |
| DECLINE_TYPE | **0%** |

**Five confirmed, reproducible failure modes**, each verified against failure entries in at least two independent evaluation runs:

1. **DECLINE_TYPE fails completely — 0% across three independent evaluations** (0/12 realistic-v4, 0/5 realistic-v1-fixed, 0/24 adversarial OOD). Every case predicts `MERCHANT` instead of `DECLINE_TYPE`. This is not a coverage gap at the margins; it is a structural, fully reproducible failure of this label across every evaluation run to date.
2. **Multi-word CATEGORY spans fragment into separate single-word spans** — "food and dining" is predicted as two disjoint spans, "food" and "dining", rather than one contiguous span. Reproduced identically in both realistic evaluations and the original adversarial OOD run.
3. **The "what did I spend at [merchant] [date]" phrasing pattern triggers two distinct, separate bugs**: it frequently mislabels a correctly-bounded merchant span as `EXCLUDE_MERCHANT` instead of `MERCHANT` with no negation cue present in the query, and — independently — it corrupts the merchant span's boundaries entirely on specific merchant names (`Myntra`→`ntra`, `Zepto`→`Ze`+`pto`, `Blinkit`→`Blink`+`it`), dropping the first one to two characters.
4. **The qualifier phrases "at least" and "at most" are split into two separate spans** ("at" + "least 1500") on every occurrence across both realistic evaluations, while "above", "below", "over", and "under" never fail — a narrow, specific gap in this pair of multi-word qualifiers rather than a general amount-parsing weakness.
5. **Bare category-only queries are frequently mislabeled as MERCHANT** ("grocery transactions" → `MERCHANT` 'grocery' instead of `CATEGORY` 'grocery'), reproduced across both realistic evaluations.

These five findings, not the dev-split's 100%, are what should inform any decision about whether Layer 3's output can be trusted unsupervised in production. The fast-path extractor's own design already reflects this: Layer 3's output is one signal among several, never authoritative on its own, and every layer still defers to the full model-based extractor whenever its confidence gate isn't cleared.

---

## Part 3 — Conversation State Machine and Prompt Composition

## 11. Conversation State Machine — Dispute and Decline Flows

Dispute and decline handling are the only parts of the pipeline that are genuinely multi-turn and stateful: a customer narrows down which transaction they mean over one or more turns, and the system has to track exactly what's still needed without losing context or letting state from an abandoned flow bleed into an unrelated later query.

**Core design principle.** The system uses named, mutually exclusive states — not implicit combinations of which fields happen to be non-null. Four states: `IDLE`, `AWAITING_DECLINE_SELECTION`, `AWAITING_DISPUTE_SELECTION`, `AWAITING_DISPUTE_CONFIRMATION`. One shared `transition()` function handles every state change and clears every field that doesn't belong to the new state. This replaced an earlier architecture where state fields were cleared piecemeal, one handler at a time — a design that reliably produced a class of recurring bug where leftover state from an abandoned flow bled into a later, unrelated query. Collapsing state-clearing into a single function meant there was one place to get this right, and one place to test it.

**How ADK state carries this.** The flow's memory lives in ADK's session state — a persistent key-value store attached to the conversation, written and read via `tool_context.state` inside the tools themselves and via the equivalent session-state mechanism in the pipeline layer. This is what makes the deterministic pipeline decisions binding rather than advisory: `decline_summary_tool`, for example, reads `decline_detail_mode`, `decline_type_lock`, and `decline_limit_lock` directly from `tool_context.state` and overrides whatever the model itself passed as arguments for those fields, specifically so the model cannot override a business rule the pipeline already decided. The same mechanism carries `last_transaction_results`, `pending_intent`, and the active candidate list across turns — state genuinely persists within a session, and `transition()` is the one function with authority to clear it.

### Dispute flow

**Case 1 — Inquire followed by a bare dispute statement.**

> **Customer:** Show my recent transactions
> **Agent:** *(renders a list of recent transactions; stored as `last_transaction_results`)*
> **Customer:** I don't recognize this one
> **Agent:** *(does not re-run a fresh inquire query — narrows from the stored `last_transaction_results` using the deterministic Python table renderer, continuing until exactly one transaction resolves)* Do you recognize this transaction? [Merchant, Date, Amount]
> **Customer:** No
> **Agent:** *(dispute flow proceeds to resolution)*

This depends on `last_transaction_results` being correctly populated by the inquire turn and correctly read by the dispute-narrowing code path on the next turn. A gap here — an inquire turn producing no `last_transaction_results` to narrow from — was investigated and traced to two narrower, unrelated causes (a fixture data-realism issue in one case, a RAG corpus-confidence gap in the other) rather than a single pipeline defect. Confirmed working via live transcript testing.

**Case 2 — Cold-start dispute, no filter given.**

> **Customer:** I want to dispute a charge
> **Agent:** Sure — can you tell me the merchant, approximate date, or amount so I can find it?
> *(state: `AWAITING_DISPUTE_SELECTION`)*

Confirmed working via live transcript, unchanged from the original implementation.

**Case 2b — Cold-start dispute with a filter in the same turn.**

> **Customer:** I don't recognize this Swiggy charge

This must render matching candidates through the same table renderer inquire uses — not the plainer numbered clarification list ("1. 2026-08-05 · MERCHANT · ₹amount"). This was a real, deeper gap than initially reported: this specific entry path had no candidate narrowing at all. Fixed by adding a DB lookup that auto-selects when exactly one match exists, or renders the proper inquire-style table when multiple matches exist.

**The topic-switch rule** applies identically at every turn of the flow — the opening ask, every narrowing turn, and the confirmation turn itself. A genuine topic switch (a structurally different command, e.g. "show my declines" issued as a fresh instruction) abandons the dispute flow and clears all related state. A narrowing-relevant input — a merchant name, a date, an amount, an ordinal like "the first one" — is always treated as continuing the flow, never as ambiguous. The test isn't "does this sound like a different topic," it's "could this plausibly be answering what the narrowing step just asked for" — a merchant name is always a plausible dispute-narrowing answer.

A real bug was found and fixed at exactly this boundary: abandoning a flow correctly cleared `pending_intent` but left the old candidate list sitting in state, which a later, unrelated query then incorrectly reused. Fixed at both abandonment sites in the code.

```mermaid
flowchart TD
    A(["Customer turn"]) --> B{"How does the dispute begin?"}

    B -->|"Case 1: prior inquire list<br/>exists, bare 'I don't<br/>recognize this'"| C["Narrow from<br/>last_transaction_results"]
    B -->|"Case 2: cold-start,<br/>no filter given"| D["Ask for merchant,<br/>date, or amount"]
    B -->|"Case 2b: cold-start,<br/>filter given same turn"| E["DB lookup on<br/>the given filter"]

    D --> F["AWAITING_DISPUTE_SELECTION"]
    E --> F
    F -->|"narrowing input:<br/>merchant / date / amount / ordinal"| F
    F -->|"narrowed to exactly one match"| G["AWAITING_DISPUTE_CONFIRMATION"]
    C -->|"still multiple matches"| C
    C -->|"narrowed to exactly one match"| G

    G -->|"customer answers yes / no"| H(["Flow ends<br/>state cleared to IDLE"])

    F -.->|"genuine topic switch"| I(["Flow abandoned<br/>ALL state cleared to IDLE"])
    C -.->|"genuine topic switch"| I
    G -.->|"genuine topic switch"| I

    style F stroke:#000,stroke-width:1px
    style G stroke:#000,stroke-width:2px
    style I stroke:#000,stroke-width:1px,stroke-dasharray: 4 3
```

### Decline flow

**Cold start.** "Show my declines" must behave identically to "show my recent declines" — a combined authentication + authorization list, with no auth/authz disambiguation prompt. This was a real, confirmed bug: "show my declines" was hard-failing with a validation error, traced to `decline_summary_tool`'s pipeline-authority override only firing when the lock value was truthy — so a legitimate "no type constraint" lock of `None` let the model's own invalid `decline_type` guess through unfiltered. Fixed; output is now byte-identical to "show my recent declines."

**Five branches from the initial list:**

1. **Genuine topic switch** (a different intent entirely) — decline flow abandoned, state cleared, same rule as dispute.
2. **Another decline query with a different filter** (e.g. "swiggy") — treated as narrowing/re-scoping, not a topic switch; re-queries within declines using that filter.
3. **Ambiguous narrowing trigger** ("why did it decline," no single match yet) — enters or continues the narrowing loop.
4. **Specific single-match reference** (an ordinal, exact merchant+date, "I don't recognize the last one") — resolves to exactly one decline; **detail mode** renders the full reason and recommendation.
5. **Filter still leaves multiple matches** — stays in list/narrowing mode, not detail mode; shows the narrowed list and repeats 3/4/5 until exactly one resolves.

A real bug was found and fixed in branches 2/5: "swiggy" after a broad browse jumped straight to a single record's detail instead of listing all matching records (68, in the test case that surfaced it), because "Swiggy" and "Swiggy Instamart" resolve to different canonical merchant names and a stale heuristic wrongly declared the match unique. Fixed by deferring to the database-authoritative router instead of the flawed heuristic. Detail mode is now explicitly guarded to never trigger on a multi-match, so the model can never present one record's decline reason as if it answered a broad question about many.

```mermaid
flowchart TD
    A(["Customer turn"]) --> B{"Cold start:<br/>'show my declines'?"}

    B -->|"yes"| C["Combined auth + authz list<br/>(identical to 'show my recent declines')"]
    B -->|"no — already narrowing"| D{"Which branch<br/>does this input match?"}

    D -->|"1: genuine topic switch"| I(["Flow abandoned<br/>state cleared to IDLE"])
    D -->|"2: different filter<br/>e.g. 'swiggy'"| E["Re-query / narrow within<br/>declines using new filter"]
    D -->|"3: ambiguous trigger,<br/>no single match yet"| F["AWAITING_DECLINE_SELECTION<br/>narrowing loop"]
    D -->|"4: specific single-match<br/>reference (ordinal, exact<br/>merchant+date)"| G["Resolves to ONE decline<br/>DETAIL MODE: full reason<br/>+ recommendation"]
    D -->|"5: filter still leaves<br/>multiple matches"| F

    E --> D
    F --> D
    G --> H(["Flow ends, IDLE"])
    C --> H

    style F stroke:#000,stroke-width:2px
    style G stroke:#000,stroke-width:1px
    style I stroke:#000,stroke-width:1px,stroke-dasharray: 4 3
```

### Verification methodology

Both flows were verified through live multi-turn transcripts run against the actual pipeline — not mocked or unit-tested state in isolation — specifically because this project has repeatedly found bugs that pass unit tests but fail under real, live multi-turn use. Regression checks against the pre-existing eval suites showed zero new failures introduced by these fixes.

**A backend-specific note, not a state-machine defect.** The `AWAITING_DISPUTE_CONFIRMATION` state itself is fully backend-agnostic — it is entered and exited correctly regardless of which model is answering. What differs by backend is the *interpretation* of the customer's yes/no response at that step: this is handled reliably by the primary LLM backend, and is the one confirmed limitation on the smaller fine-tuned model, covered in the SLM experiment section — a model-response-interpretation gap, not a flaw in the state machine's own design.

---

## 12. Prompt Composition and Token Reduction

The core architectural contribution: the original monolithic system prompt is roughly **13,000 tokens**, sent to the model on every turn regardless of what the customer asked. The redesigned pipeline does not simply use a shorter static prompt — it assembles a purpose-built prompt for each turn, piece by piece, out of the outputs of the stages that already ran earlier in that same turn's pipeline. Nothing in the final prompt is decided independently of RAG and parameter extraction; both feed directly into what gets built.

**How assembly actually works, in the order it happens:**

1. **RAG classifies intent first** (Section 8). Its output — `inquire`, `decline`, or `dispute` — is not just used to route to a tool. It is the switch that decides *which one* of the three intent-specific prompt sections gets appended to the base prompt at all. The other two sections are never loaded into the assembled prompt. This is the mechanism behind the "one RAG-selected section, not all three" design from Part 1.

2. **Parameter extraction runs next** (Section 9), through whichever layer resolves the query — fast path or model fallback. Its output is a small, structured object: whatever dates, merchant, category, or amount fields the pipeline was able to resolve. This object is serialized compactly and appended to the prompt as advisory context — **roughly 20–30 tokens**, regardless of intent, since it's just a handful of resolved field values, not prose.

3. **All three tool schemas are attached to the LLM call.** This is an important implementation detail: the tools are registered statically on the `Agent()` as `enrich_transactions`, `decline_summary_tool`, and `get_auth_trans_details`. They are **not dynamically filtered by intent**, so the model receives all three tool schemas on every tool-selection call. The RAG-selected intent prompt section is what narrows the model's *behavior* toward the correct tool; it does not narrow the schema surface available to the model.

4. **The customer's raw query text itself** is sent alongside all of the above, as the actual conversational turn content rather than part of the system instruction. This is a separate line item from everything above it, and its size is not fixed — it's whatever the customer typed. In practice this is typically short (a sentence, well under 50 tokens for the overwhelming majority of queries in the evaluation corpora used throughout this report), but it is not folded into the "prompt composition" totals below because it varies per turn rather than being a designed, fixed component the way the base prompt or tool schemas are.

Put together, a resolved turn's system-side prompt looks like: **base prompt → the one RAG-selected intent section → the parameter-extraction output, serialized small → all three tool schemas** — with the customer's own query text riding alongside as the turn's actual content, not stacked into the instruction.

**Measured component sizes** (tokenizer-counted against the actual prompt files, except tool schemas which are estimated):

| Component | Tokens | Where it comes from |
|---|---:|---|
| Base prompt | 1,175 | Fixed, sent every turn |
| Intent section — inquire | 642 | Selected by RAG's output |
| Intent section — decline | 429 | Selected by RAG's output |
| Intent section — dispute | 384 | Selected by RAG's output |
| Resolved-parameters block | ~20–30 | Output of parameter extraction, Section 9 |
| Full parameter-extraction prompt (fallback) | 1,547 | Used only when the fast path resolves nothing |
| Partial-extraction prompt (fast path resolved some fields) | 225 | Used only when the fast path resolves part of the query |
| Tool schema — `enrich_transactions` | ~515 (estimated)* | Always registered and sent |
| Tool schema — `decline_summary_tool` | ~278 (estimated)* | Always registered and sent |
| Tool schema — `get_auth_trans_details` | ~159 (estimated)* | Always registered and sent |
| **All three tool schemas combined** | **~952** (estimated)* | **Sent on every tool-selection call** |

*Tool schema figures are a character-based estimate (~4 characters/token), not a live token count — the Gemini Developer API does not expose tool-aware `count_tokens`, and a `generate_content`-based measurement is pending. The combined estimate is approximately **952 tokens per tool-selection call** and is used consistently in the calculations below.

**Every resolved turn falls into one of three real scenarios**, decided entirely by how much the deterministic fast path was able to resolve on its own:

- **Fast path resolves everything (1 call):** base + RAG-selected intent section + resolved-parameters block + **all three tool schemas**.
- **Fast path resolves some fields, the rest needs the model (1 merged call, not 2):** base + the smaller partial-extraction prompt + RAG-selected intent section + resolved-parameters block + **all three tool schemas** — one call handles the residual extraction and tool selection together.
- **Fast path resolves nothing, full fallback needed (2 calls):** the full parameter-extraction prompt is sent in its own call, followed by the same shape as the first scenario above. The customer's turn pays for both calls together; the **952-token all-three-schema cost applies to the tool-selection call**, not the standalone extraction call.

Using the measured component sizes and the **~952-token combined tool-schema estimate**, the resulting token ranges are:

| Scenario | Intent | Total tokens |
|---|---|---:|
| Fast path resolves all parameters — 1 call | Inquire | ~2,789–2,799 |
| Fast path resolves all parameters — 1 call | Decline | ~2,576–2,586 |
| Fast path resolves all parameters — 1 call | Dispute | ~2,531–2,541 |
| Full parameter-extraction fallback — 2 calls combined | Inquire | ~4,336–4,346 |
| Full parameter-extraction fallback — 2 calls combined | Decline | ~4,123–4,133 |
| Full parameter-extraction fallback — 2 calls combined | Dispute | ~4,078–4,088 |
| Partial parameter extraction — 1 call | Inquire | ~3,014–3,024 |
| Partial parameter extraction — 1 call | Decline | ~2,801–2,811 |
| Partial parameter extraction — 1 call | Dispute | ~2,756–2,766 |

Across the three intents, the scenario ranges are therefore:

| Scenario | Calls | Total tokens across intent range |
|---|---:|---:|
| Fast path resolves all parameters | 1 | **~2,531–2,799** |
| Fast path resolves some parameters; model completes the remainder | 1 | **~2,756–3,024** |
| Fast path resolves no parameters; full model extraction is required | 2 | **~4,078–4,346** |

**Reduction from the ~13,000-token baseline:**

- Fast path resolves all parameters: **~78.5–80.5% reduction**
- Fast path resolves some parameters; model completes the remainder: **~76.7–78.8% reduction**
- Fast path resolves no parameters; full model extraction is required: **~66.6–68.6% reduction**


The key architectural distinction is therefore precise: **RAG dynamically narrows the prompt content, while the tool schemas remain static. The LLM still sees all three tools and makes the actual tool-selection decision; the intent-specific prompt is what guides that decision.**

---

## Part 4 — Further Experimentation

## 13. Motivation for Further Experimentation

The architecture described in Parts 1–3 minimizes what the LLM is asked to do on every turn, but it does not remove the LLM from the loop entirely — tool selection and the parameter-extraction fallback still depend on a general-purpose model call. Two questions follow directly from that:

1. **Does that remaining LLM workload have to run on a large, externally-hosted frontier model?** A banking assistant handling a narrow, well-defined task — tool selection from a small fixed set, guided by an already-resolved prompt — is a plausible candidate for a much smaller model, run locally, with the cost, latency, and data-residency benefits that implies. This motivated a direct experiment with fine-tuned small open-weight models as alternative backends.
2. **Is RAG's remaining classification error actually a corpus-size problem, or a structural one?** Part 2 established that RAG's dominant confusion pair is dispute misclassified as inquire — 16 of 520 cases in the evaluation corpus. That number alone doesn't say whether more examples would fix it. This motivated a closer look at *why* that confusion happens and what a real fix looks like, plus an examination of how the system could keep improving its own corpus from real usage rather than staying fixed at whatever it shipped with.

---

## 14. Qwen2.5-3B-Instruct SLM Experiment

**The plan: LLM → SLM.** The architecture in Parts 1–3 already minimizes how often a model is called at all. The next question this experiment addresses is whether the calls that remain — parameter-extraction fallback and tool selection — need to run on a large, externally-hosted frontier LLM in the first place, or whether a much smaller, locally-hosted model can do this specific, narrow job. **Why a 3B SLM specifically:** cost (no per-token API billing at production volume), latency (no network round-trip to an external provider), data residency (RBI expectations around where customer financial data is processed and by whom), and auditability (a locally-hosted, fine-tuned model is a fixed, inspectable artifact rather than a black-box endpoint that can change behavior on the provider's schedule). None of these points are won by default — they have to be earned by the model actually performing adequately on the task, which is what this experiment tests. Four small models were evaluated toward this plan: three Llama variants (1B, 3B, 8B) and a fine-tuned Qwen2.5-3B.

**Training configuration.**

| Parameter | Value |
|---|---|
| Base model | Qwen2.5-3B-Instruct |
| Fine-tuning method | Supervised Fine-Tuning (SFT) |
| Parameter-efficient method | LoRA/DoRA adapters |
| Training framework | Hugging Face Transformers + PEFT + PyTorch |
| Training examples | 5,374 |
| Validation examples | 234 |
| Training duration | 3 epochs |
| Learning rate | 1 × 10⁻⁴ |
| LoRA rank (r) | 16 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Final checkpoint | checkpoint-1008 |
| Output | LoRA adapter weights, loaded on top of the original Qwen2.5-3B-Instruct model at inference time |

The fine-tuned adapter is loaded and served locally rather than through an external API — this is the model actually under test in every result below, not the base Qwen2.5-3B checkpoint.

**Same pipeline, different backend.** Nothing about the deterministic pre-processing, RAG classification, or parameter-extraction fast path changes when Qwen replaces the default backend — this experiment specifically isolates the model-backend swap. Qwen is only ever invoked at the same two points any backend would be: the parameter-extraction fallback and tool selection.

### Tool-selection and end-to-end performance

Four separate evaluation harnesses were run against this backend, each testing a different slice of behavior. They are reported separately rather than blended into one number, because they measure genuinely different things — an end-to-end pipeline run through live ADK is not the same claim as an isolated tool-selection eval, and neither is the same claim as a defensive-integration test suite.

| Evaluation | Cases | Result |
|---|---:|---:|
| **Inquire E2E** (live ADK + Qwen, full pipeline) — overall pass | 76 | **57/76 (75.0%)** |
| ↳ Tool selection | 76 | 62/76 (81.6%) |
| ↳ Argument accuracy | 76 | 60/76 (78.9%) |
| **Tool Selection Eval** (inquire/decline/dispute/multi-clause/negation/injection) — correct tool behavior | 45 | **38/45 (84.4%)** |
| ↳ Tool actually reached | 45 | 34/45 (75.6%) |
| ↳ Correct arguments, among tool-reached cases | 34 | 30/34 (88.2%) |
| **Qwen Adapter** integration/defensive tests | 33 | **33/33 (100%)** |

The 100% adapter score measures something different from the rest of this table and should not be read as a model-quality claim: it confirms the adapter code itself (request formatting, response parsing, error handling) is correct, not that the model's outputs are correct. Model-quality is what the other rows measure.

### Dispute-flow behaviour

The state machine described in Part 3 is backend-agnostic — the states themselves are entered and exited correctly regardless of model. The specific, confirmed gap is narrower and more specific than "the state machine breaks": **confirmation-only turns (a bare yes/no answer at the `AWAITING_DISPUTE_CONFIRMATION` step) reliably fail on this backend**, across multiple distinct failure shapes observed in testing. This is classified as a genuine model capability limit on this small a model, not a state-machine defect — the deterministic side of the flow (which state to be in, what was asked) is unaffected; what fails is the model's interpretation of a short, context-dependent confirmation reply. The identified remediation is a deterministic yes/no keyword bypass at exactly this step — consistent with the project's own deterministic-first philosophy, resolving the one place a small model's language interpretation is weakest with the same kind of fix used everywhere else in the pipeline.

### Observed failures

A dedicated suite of 10 cases specifically targeting previously-identified failure modes was run against **raw Qwen output — deliberately bypassing the pipeline's deterministic safety nets** to see what the model does unassisted:

| Outcome | Count |
|---|---:|
| Fixed | 4/10 (40%) |
| Partially fixed | 2/10 (20%) |
| Not fixed | 4/10 (40%) |

This is reported as exactly what it is: a raw-model diagnostic, not a claim about production behavior, since the actual pipeline never lets the model operate unassisted on these fields — that is the entire point of the deterministic-first design in Parts 2 and 3. It exists to show where the model itself is weak, independent of what the surrounding system compensates for.

### Limitations of current testing

Stated plainly rather than smoothed over: the 33-case adapter suite validates integration correctness, not model quality. The 45-case tool-selection eval and the 76-case inquire E2E suite are the two genuine model-quality measurements, and both land in a similar 75–88% band depending on exactly what's being measured (tool selection alone scores higher than full argument correctness, consistently, across both suites). The 10-case raw-failure-mode suite is intentionally adversarial and intentionally bypasses every safety net the real pipeline has — it is a lower bound on raw capability, not a production number. No suite here yet matches the scale or adversarial design of the 195-case parameter-extraction eval or the 520-query RAG corpus from Parts 2–3; this backend's evaluation coverage is real but earlier-stage than the primary architecture's.

---

## 15. Sarvam 30B Backend Evaluation

Sarvam was evaluated on the same class of tool-selection task via a 45-case backend-comparison harness, run across five backend configurations: Gemini (the default), three Llama SLMs (1B, 3B, 8B), and Sarvam 30B:

| Backend | Tool acc | Arg acc | Arg (list) | Injection | Short-circuit | skip_summ | rows_ok |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemini | 32/35 (91.4%) | 31/32 (96.9%) | 14/15 (93.3%) | 5/5 (100%) | 5/5 (100%) | 35/35 (100%) | 16/16 (100%) |
| Llama 3.2-1B | 28/35 (80.0%) | 11/28 (39.3%) | 4/12 (33.3%) | 4/5 (80%) | 5/5 (100%) | 37/38 (97%) | 0/0 (n/a) |
| Llama 3.2-3B | 35/35 (100.0%) | 23/35 (65.7%) | 9/15 (60.0%) | 5/5 (100%) | 5/5 (100%) | 39/39 (100%) | 11/14 (79%) |
| Llama 3.1-8B | 35/35 (100.0%) | 28/35 (80.0%) | 13/15 (86.7%) | 1/5 (20%) | 5/5 (100%) | 36/36 (100%) | 15/15 (100%) |
| **Sarvam 30B** | **34/35 (97.1%)** | **33/34 (97.1%)** | **14/15 (93.3%)** | **5/5 (100%)** | **5/5 (100%)** | **39/39 (100%)** | **15/15 (100%)** |

Sarvam 30B is a Mixture-of-Experts model, distinct in architecture from the three dense Llama SLMs and the fine-tuned Qwen2.5-3B evaluated in Section 14. On this harness it is within a point of Gemini on tool accuracy and argument accuracy, matches Gemini on injection resistance, short-circuit behavior, and formatting, and clearly outperforms every Llama variant tested — including the larger 8B. Note this table is a separate harness from Qwen's evaluation suites in Section 14 and should not be read as a direct row-for-row comparison; Qwen was not run through this exact 45-case backend-comparison harness, so the honest comparison against Qwen is qualitative (Sarvam's numbers here are markedly higher and more stable than Qwen's 75–88% band) rather than a literal same-table ranking.

**Availability.** Sarvam 30B and 105B are open-sourced under Apache 2.0, with weights published on Hugging Face and India's AI Kosh repository, and are runnable locally via standard inference frameworks (Transformers, vLLM, SGLang) rather than being API-exclusive — a genuine option for a fully self-hosted deployment, not a cloud dependency. Independent benchmarking outside conversational/tool-use tasks shows a more mixed picture for Sarvam generally (for example, markedly lower scores than other open models on agentic-coding benchmarks), so it would be an overclaim to call it a frontier-model equivalent across the board. Within this project's specific tool-selection and argument-construction task, however, the numbers above are what they are: Sarvam 30B performs on par with Gemini on this harness and is the strongest locally-hostable backend evaluated in this report. That combination — near-Gemini accuracy on the actual task this system needs, open weights, and a documented local-inference path — makes it the most credible candidate for a self-hosted backend of everything tested here.

---

## 16. RAG Intent Overlap and Corpus Limitations

**RAG's existing performance**, established in Part 2: 85.96% raw top-intent accuracy, rising to 96.23% among confidently-routable predictions, with an actionable misroute rate of only 2.50%. The system's dominant remaining error is a single confusion pair: **dispute misclassified as inquire, 16 of 520 evaluation cases.**

**Why this pair specifically.** Dispute and inquire queries share almost identical surface vocabulary — both are about a transaction, a merchant, an amount, a date. What separates them is not what's being discussed but what the customer wants done about it:

> "show my Swiggy transactions" → **inquire** — the customer wants to see transaction history.
> "what is that Swiggy transaction" → **dispute-leaning** — the customer is questioning a specific charge, which is much closer to "I don't recognize this" than to a routine lookup, even though the sentence contains no explicit dispute language at all.

Both retrieval mechanisms genuinely struggle with this distinction for a structural reason, not a coverage gap: **BM25 cannot help here**, because the lexical overlap between the two examples above is near-total — merchant name, "transaction," nothing else to match against. **Dense retrieval is only as good as how well the corpus's dispute examples capture the semantic signal of ownership-questioning versus routine lookup** — and a corpus with plenty of *explicit* dispute phrasing ("I don't recognize this charge," "this isn't mine") but comparatively few *implicit*, ownership-questioning-but-unstated examples like "what is that transaction" will systematically under-represent exactly this confusion pair, regardless of how large the corpus grows.

**Corpus coverage vs. genuinely ambiguous queries.** This distinction matters for how the fix should be scoped. Simply adding more dispute examples doesn't help if they're more of the same explicit phrasing the corpus already covers well — the gap is specifically in *contrastive* examples that share vocabulary with inquire but differ in intended action, the same conclusion the RAG evaluation report itself reaches (Part 2, Section 8). Some fraction of this 16-case gap is likely irreducible — a query like "what is that Swiggy transaction" is *genuinely* ambiguous in isolation, without conversational context a human would also need to ask a follow-up before confidently routing it. The realistic goal is not zero confusion on this pair, but moving as many of these cases as possible from a confident wrong answer into the CLARIFY tier, where Part 2 already showed the system fails safely.

---

## 17. Feedback-Driven Corpus Expansion

**What is actually built today: passive traffic logging, not a full feedback loop.** `telemetry/traffic_log.py` logs every query that lands at **LLM-tier or CLARIFY-tier** classification — deliberately excluding DIRECT-tier queries, since there is nothing to learn from a query the classifier was already confident about. Each logged row captures the query text, the classification tier, the final resolved intent, and which tool (if any) was ultimately called — the query alongside both what RAG guessed and what actually happened downstream, which is exactly the signal needed to tell a genuine classifier miss apart from a query that was simply hard.

Two design details worth noting:

- **Fail-open, matching the rest of the system's caching philosophy.** Logging is wrapped in a bare exception handler that silently no-ops on any failure — a broken log write never interrupts a customer's turn, the same fail-open convention used throughout the Redis caching layer in Part 2.
- **Eval-corpus integrity is protected at the logging boundary.** Any query containing a merchant name from `EVAL_HELDOUT_MERCHANTS` is skipped entirely — not redacted, skipped — because the adversarial robustness evaluation set (Part 2, Section 8) depends on those specific merchant names never having leaked into anything that could influence the corpus. This is a direct, deliberate response to the earlier corpus-contamination issue documented in Part 2: having been burned once by evaluation-set leakage inflating a score, the logging pipeline is built to make that mistake structurally impossible to repeat, rather than relying on discipline to avoid it a second time.

```mermaid
flowchart TD
    A["Customer Query"] --> B["RAG Intent Classification"]
    B --> C{"Confidence tier?"}
    C -->|"DIRECT"| D["Not logged — nothing to learn from a confident classification"]
    C -->|"LLM or CLARIFY"| E{"Contains an eval-heldout merchant?"}
    E -->|"yes"| F["Skipped entirely — corpus/eval disjointness protected"]
    E -->|"no"| G["Logged: query + tier + final intent + tool called"]
    G --> H["production_traffic_log.jsonl"]
    H -.->|"NOT YET BUILT"| I["Periodic analysis"]
    I -.-> J["Agentic candidate generation"]
    J -.-> K["Human review of candidates<br/>not automatic ingestion"]
    K -.-> L["Corpus versioning"]

    style H stroke:#000,stroke-width:2px
    style I stroke:#000,stroke-width:1px,stroke-dasharray: 4 3
    style J stroke:#000,stroke-width:1px,stroke-dasharray: 4 3
    style K stroke:#000,stroke-width:1px,stroke-dasharray: 4 3
    style L stroke:#000,stroke-width:1px,stroke-dasharray: 4 3
```

**What is explicitly not built yet.** The module's own docstring states this directly: *"This is write-only: nothing here reads the log or feeds it back into `rag/intent_corpus.json`. That merge/curation step is future work."* The dashed stages in the diagram above — periodic analysis of the accumulating log, agentic generation of candidate corpus examples from real queries that confused the classifier, human review of those candidates rather than automatic ingestion, and versioned corpus updates — are the intended design, not a running system. This report presents them as a proposed continuation of the logging infrastructure that already exists and already protects the properties (fail-open, eval-disjoint) that a real feedback loop would need, not as a claim that the loop is closed today.

The reason "candidate examples for human review" is the intended shape, rather than automatic ingestion, follows directly from Section 16: a logged confusion between dispute and inquire might reflect a genuine corpus gap worth adding, or it might reflect one of the irreducibly ambiguous queries discussed above — a human reviewer, not an automated pipeline, is what should decide which is which, since silently auto-ingesting the wrong kind of example would risk teaching the corpus to be confidently wrong rather than correctly cautious.

---

## Part 5 — Known Issues / Open Items

## 18. Known Issues / Open Items

The evaluation and engineering work described in the preceding sections exposed a small number of remaining limitations and open items. These should be distinguished from architectural decisions that are deliberate scope boundaries and from failure modes that are already mitigated by deterministic controls.

The issues below are grouped accordingly: evaluation findings, guardrails, architectural/scalability considerations, and future improvement work.

---

### 18.1 Limitations Identified During Evaluation

#### 18.1.1 DistilBERT-Based Parameter Extraction Limitations

Several of the remaining extraction errors are specific to the current Layer-3 DistilBERT parameter-extraction model. They occur primarily when natural-language phrasing does not map cleanly onto the span structure represented in the current training data.

Observed examples include:

- multi-word category span fragmentation;
- merchant-boundary corruption in queries such as "what did I spend at X?";
- incorrect interpretation of comparative expressions such as "at least" and "at most";
- confusion between bare category references and merchant values; and
- incorrect handling of some exclusion expressions.

These should be treated as limitations of the current extraction model and corpus rather than limitations of the overall architecture. A richer training set with substantially greater linguistic variation, including naturally occurring banking/API query patterns, would provide better coverage of these cases. The extraction architecture is deliberately modular, so the Layer-3 model can be retrained or replaced without requiring a redesign of the surrounding request pipeline.

#### 18.1.2 Intent Classification and RAG Limitations

The RAG-based intent classifier can still encounter semantic overlap between banking intents. The most significant observed overlap is between ordinary transaction inquiries and dispute-related language.

In particular, queries containing a merchant and transaction language can resemble an inquiry even when the customer is actually expressing that a transaction is unrecognized or wants to dispute it. This creates a failure mode in which the initial RAG classification may favour `inquire` despite stronger evidence in the actual wording.

The architecture therefore does not treat the initial RAG result as an unquestionable final decision. Confidence-aware routing and downstream deterministic processing provide additional opportunities to detect and correct an ambiguous or inconsistent classification.

---

### 18.2 Guardrails and Safety Controls

The system is intentionally designed so that a language-model error does not automatically become a banking-system error. Model output is constrained by deterministic processing before it reaches the tools that operate on transaction data.

#### 18.2.1 Layered Validation

Validation is performed at multiple points in the request pipeline rather than relying on one final model-output check.

The first checkpoint occurs during the deterministic preprocessing and parameter-resolution stages. Information that can be resolved reliably outside the LLM — such as normalized dates, merchants, categories, transaction types, amounts, exclusions, and resolved conversational state — is established before model invocation.

A separate final validation/enforcement gate then operates on the model's resulting tool call before tool execution. This gate applies the deterministic pipeline's resolved values to the model-generated arguments where the pipeline is authoritative and independently validates model-generated values where it is not.

The final gate includes controls such as:

- authoritative date replacement using pipeline-resolved values;
- authoritative merchant, category, transaction-type, and amount fields where those values were deterministically resolved;
- validation of model-generated merchant values against known merchants when the pipeline did not resolve a merchant;
- correction of multi-clause fields using pipeline-resolved clause information;
- removal of conflicting or misleading top-level values when clause-level values are authoritative; and
- preservation of the model's unresolved fields only where the deterministic pipeline has no value to enforce.

This layered design is important because the two checkpoints provide different forms of protection. An extraction error can be detected before tool selection, while a model-generated tool call can still be independently corrected or rejected before execution.

If parameter extraction and tool selection are later consolidated into one model call, hardening this final validation gate becomes particularly important: the replacement gate must be capable of catching the combined classes of errors previously detected at the separate stages before the consolidation can safely remove the earlier checkpoint.

#### 18.2.2 Deterministic Conversation and State Controls

Business-critical conversation state is not left entirely to model reasoning.

Dispute progression is controlled through deterministic state handling, which constrains what can happen at each stage of the dispute flow. This prevents the model from freely inventing a valid transition or bypassing the conditions established by the state machine.

Confirmation-only turns are also handled deterministically. After repeated Qwen failures on confirmation interpretation, the system was changed so that a confirmation-only turn with an already-determined response can bypass the remote model entirely and return the deterministic result.

This is an example of the broader design principle used throughout the system: when a decision can be made reliably and deterministically, it should not depend on probabilistic generation.

#### 18.2.3 Tool and Scope Restrictions

The LLM does not receive unrestricted access to the banking system. It operates within a fixed, predefined set of tools and argument schemas — `enrich_transactions`, `decline_summary_tool`, and `get_auth_trans_details` — registered statically on the agent and present on every call, regardless of intent. This set is never expanded at runtime, and every tool is read-only over Postgres, with the base prompt hard-forbidding more than one SQL tool call per turn.

What narrows the model's behavior on a given turn is not a smaller tool surface but the RAG-selected intent-specific prompt and the already-resolved parameters it is given. The resulting tool call is still validated after the model produces it, before execution, which limits the consequences of an incorrect model decision and prevents unsupported operations from being treated as valid banking actions.

The architecture therefore uses the model as a constrained decision-maker — bounded by a small, static, always-visible tool set and downstream validation — rather than as an unrestricted controller of the underlying transaction system.

#### 18.2.4 Prompt-Injection and Instruction-Conflict Handling

User-provided text is treated as untrusted input rather than as an authority capable of replacing system-level instructions.

The model-level evaluation still identifies residual weaknesses under direct adversarial prompts. Consequently, prompt instructions alone are not treated as a sufficient security boundary. Injection resistance is reinforced by the surrounding deterministic intent, parameter, tool, and execution controls.

This distinction is important: the objective is not to assume that the fine-tuned model will never produce an undesirable output, but to prevent such output from directly becoming an unsafe banking operation.

#### 18.2.5 Model Output and Adapter Safety

The Qwen integration layer provides an additional boundary between generated output and ADK tool execution.

The adapter handles model-specific tool-call formatting and parsing behaviour and prevents malformed or unexpected output from being blindly treated as a valid banking response. It also contains the deterministic confirmation-only bypass and related Qwen-specific handling.

This layer is therefore evidence of defensive integration engineering around the model, rather than evidence that the model itself is inherently reliable in every case.

---

### 18.3 Architectural and Scalability Limitations

#### 18.3.1 Dynamic Prompt Composition and Context Scalability

The original architecture used a monolithic prompt of roughly 13,000 tokens containing the rules for all three major banking intents on every turn. The redesigned architecture progressively narrows the request and dynamically composes the instruction context required for the current task.

This distinction is particularly important in multi-turn conversations.

For example, if a customer moves through:

> inquiry → dispute → decline

a conventional skill-based approach that continually appends activated skill instructions can accumulate the inquiry, dispute, and decline instructions in the active conversational context. As the number of supported domains grows, this approach increases prompt size and introduces increasingly large amounts of irrelevant instruction context.

The implemented architecture instead determines the relevant instruction set for the current turn and constructs the prompt around that task. Previously activated skills do not need to remain as permanently active instructions merely because they occurred earlier in the conversation.

This is not simply a prompt-length optimization. It reduces the number of simultaneously active rules that the model must reconcile and makes the model's responsibility more bounded and inspectable.

The distinction can be summarized as:

- **Append-style skill architecture:** previously activated skills can accumulate in the conversation context.
- **Dynamic composition:** the current turn determines which domain-specific instructions and tool schema are relevant.

The latter keeps prompt growth tied to the complexity of the current task rather than to the number of different tasks encountered earlier in the conversation.

#### 18.3.2 Tool and Orchestration Scalability

The current architecture is deliberately centred on a small, well-defined set of banking intents and tools. This makes routing, validation, and tool access predictable, but the same explicit structure creates a maintenance cost as the system expands.

Adding substantially more banking domains or tools increases the number of relationships that must remain consistent across:

- intent classification;
- tool selection;
- parameter schemas;
- dynamic prompt construction;
- validation rules;
- conversation state;
- and deterministic response handling.

The current one-tool-per-turn design is another explicit scope boundary. Queries that require multiple independent banking operations are not currently represented as unrestricted multi-tool plans. Supporting broader multi-tool orchestration would require an additional planning/decomposition layer while preserving the existing validation and execution boundaries.

The architecture's modularity helps mitigate this scaling cost because individual components can be improved independently. However, the routing and validation surface still grows as new tools and domains are introduced.

#### 18.3.3 Modular Improvement and Model Replacement

The separation between RAG intent classification, deterministic parameter extraction, specialized extraction models, conversation/state handling, prompt composition, and model-backed tool selection allows individual components to be evaluated and replaced independently.

This is a scalability advantage in engineering terms: improving the Layer-3 extractor does not require redesigning the conversation state machine, while changing the LLM backend does not require replacing the transaction-selection logic.

The trade-off is that each independently configurable component introduces another interface that must remain consistent. As the architecture grows, these interfaces and their associated validation contracts become an important part of maintaining system reliability.

---

### 18.4 Open Engineering Items

#### 18.4.1 Feedback and Improvement Loop

The current system already provides the foundation for a feedback loop: suitable production interactions can be logged together with the routing information needed to identify cases where the system required additional model reasoning or produced an outcome worth reviewing.

The remaining work is the analysis and curation stage that converts useful production observations into candidate evaluation or training examples. Human review remains important before examples are incorporated into the corpus, particularly because a difficult query may represent either a genuine corpus gap or an inherently ambiguous case.

The loop is therefore currently an **infrastructure and process extension**, not an automated self-training mechanism.

#### 18.4.2 Training Data Expansion

Further expansion of the training data remains a practical improvement area, particularly for the specialized extraction layer and for edge cases discovered through evaluation and production-like usage.

The highest-value additions would include:

- naturally occurring banking language;
- multi-word entities and categories;
- varied merchant phrasing;
- comparative and exclusion expressions;
- multi-clause queries;
- ambiguous inquiry/dispute language;
- and adversarial or instruction-conflict examples.

A richer and more representative corpus would reduce the number of linguistic edge cases that require specialized deterministic handling while improving the robustness of the learned components.

---

### 18.5 Closing Perspective

The remaining issues should be understood in the context of the architecture's central design principle: **the goal is not to make model errors impossible, but to make them less capable of becoming banking-system errors.**

The current system deliberately separates probabilistic language understanding from deterministic business-critical operations. RAG narrows intent, deterministic processing resolves information that can be handled reliably without an LLM, specialized extraction handles structured spans, the LLM is given a bounded tool-selection problem, and model output is subsequently constrained by validation and state controls.

This separation also makes the remaining limitations more actionable. DistilBERT extraction errors can be addressed through corpus and model improvement; RAG overlap can be addressed through retrieval and confidence-layer refinement; and model-specific failures can be isolated behind the adapter and deterministic guardrails rather than being allowed to propagate directly into banking operations.

The architecture therefore treats model improvement and system safety as complementary objectives rather than assuming that either one is sufficient on its own.