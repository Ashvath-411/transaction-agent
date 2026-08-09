from collections import defaultdict

from rag.retriever import retrieve


HIGH_CONFIDENCE_THRESHOLD = 0.90
# Below DIRECT and above this -> LLM tier (route with the RAG intent, let the
# tool-selection model override). Set to 0.65, not 0.70: on the disjoint
# held-out eval, 0.70 sent many CORRECT-intent novel phrasings (conf 0.65-0.69)
# to "please rephrase". 0.65 recovers them (+6pts actionable) with ZERO change
# to noise handling (genuinely-ambiguous fragments still clarify). Going lower
# (0.55-0.60) buys more recall but starts routing mid-confidence noise — see the
# threshold sweep in the Part-B report; 0.65 is the no-regret point.
#
# EXPERIMENTAL (2026-07-27): dropped to 0.50, dev-swept per
# tests/SPLIT_POLICY.md's single-look rule. v2_dev (larger, disjoint
# set) regressed -1.22pts combined; TEST-set showed a small pooled
# gain (+1.71pts) but live pipeline_accuracy_stats filter accuracy
# dropped -4.65 to -5.27pts, a larger and more directly-measured
# correctness cost than the resolution-rate gain. Reverted to 0.65 --
# the original no-regret point from the prior 0.55-0.60 sweep. Do not
# re-try values below 0.65 without addressing why lower-confidence
# intent matches disproportionately fail parameter extraction.
LOW_CONFIDENCE_THRESHOLD = 0.65

# Absolute match-quality floor on the single best retrieved example's RRF score.
# `confidence` is purely RELATIVE (score-ratio + margin), so a query that matches
# nothing can still score DIRECT when its junk neighbours happen to share an
# intent (e.g. "huh?" -> inquire at confidence 1.0). The structural minimum RRF
# is 1/(k+1) ≈ 0.0164 — the value produced when the top doc is rank-1 in a SINGLE
# retrieval source and absent from the other, i.e. no cross-source agreement.
#
# The floor is GATED to short inputs (<= MIN_MATCH_TOKENS words). On the disjoint
# eval, an ungated floor also nuked genuinely-clear novel multi-word queries
# ("card got knocked back at checkout" -> decline conf 1.00) to CLARIFY, because
# a held-out merchant / unseen phrasing scores just as low as noise. Token count
# is what actually separates them: true noise ("huh?", "idk", "hmm") is 1-2
# tokens, while a real request that names an action is longer. So we only apply
# the "matched nothing" gate to very short inputs; longer novel phrasings route
# on confidence as normal.
MIN_MATCH_RRF = 0.020
MIN_MATCH_TOKENS = 2

SCORE_RATIO_WEIGHT = 0.60
MARGIN_WEIGHT = 0.40
def aggregate_scores(
    results: list[dict],
) -> dict[str, float]:
    """
    Aggregate RRF scores by intent.
    """
    intent_scores = defaultdict(float)

    for result in results:

        intent_scores[
            result["intent"]
        ] += result["rrf_score"]

    return dict(intent_scores)


def calculate_confidence(
    results: list[dict],
    intent_scores: dict[str, float],
) -> tuple[str, float, float, str]:
    """
    Calculate the predicted intent and confidence.
    """

    if not intent_scores:

        return (
            "unknown",
            0.0,
            0.0,
            "unknown",
        )

    ranked_intents = sorted(
        intent_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    winning_intent = ranked_intents[0][0]
    winning_score = ranked_intents[0][1]

    if len(ranked_intents) > 1:

        runner_up_intent = ranked_intents[1][0]
        runner_up_score = ranked_intents[1][1]

        margin = (
            winning_score - runner_up_score
        ) / winning_score

    else:

        runner_up_intent = None
        runner_up_score = 0.0
        margin = 1.0

    total_score = sum(
        intent_scores.values()
    )

    score_ratio = (
        winning_score / total_score
    )

    confidence = (
            SCORE_RATIO_WEIGHT * score_ratio
            + MARGIN_WEIGHT * margin
    )

    return (
        winning_intent,
        confidence,
        margin,
        runner_up_intent,
    )


def classify_intent(
    query: str,
) -> dict:
    """
    Predict the user's intent.
    """
    results = retrieve(
        query=query,
    )

    intent_scores = aggregate_scores(
        results
    )

    intent, confidence, margin, runner_up = calculate_confidence(
        results,
        intent_scores,
    )
    if confidence >= HIGH_CONFIDENCE_THRESHOLD:

        decision = "DIRECT"

    elif confidence >= LOW_CONFIDENCE_THRESHOLD:

        decision = "LLM"

    else:

        decision = "CLARIFY"

    # Match-quality gate (short inputs only): a 1-2 token utterance that also
    # matched nothing is noise ("huh?", "idk") — even if its junk neighbours
    # gave it a high relative confidence. Longer inputs are exempt so novel
    # multi-word phrasings aren't punished for being far from the corpus.
    top_rrf = max((result["rrf_score"] for result in results), default=0.0)
    if len(query.split()) <= MIN_MATCH_TOKENS and top_rrf < MIN_MATCH_RRF:
        decision = "CLARIFY"

    agreement = (
        sum(
            1
            for result in results
            if result["intent"] == intent
        )
        / max(len(results), 1)
    )

    return {
        "intent": intent,
        "confidence": confidence,
        "decision": decision,
        "agreement": agreement,
        "margin": margin,
        "runner_up": runner_up,
        "intent_scores": intent_scores,
        "results": results,
    }



def print_prediction(
    prediction: dict,
) -> None:
    """
    Pretty-print the classifier output.
    """
    print()

    print(
        f"Predicted Intent : {prediction['intent']}"
    )

    print(
        f"Confidence       : {prediction['confidence']:.2%}"
    )

    print(
        f"Decision         : {prediction['decision']}"
    )

    print(
        f"Top Intent Score : "
        f"{prediction['intent_scores'][prediction['intent']]:.4f}"
    )
    print(
        f"Agreement        : "
        f"{prediction['agreement']:.2%}"
    )
    print(
        "Margin           : "
        + (
            f"{prediction['margin']:.2%}"
            if prediction["margin"] is not None
            else "N/A"
        )
    )

    print(
        "Runner-up Intent : "
        + (
            prediction["runner_up"]
            if prediction["runner_up"] is not None
            else "N/A"
        )
    )

    print()

    print(
        "Intent Scores:"
    )

    for intent, score in sorted(
        prediction["intent_scores"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):

        print(
            f"  {intent:<15} {score:.4f}"
        )

    print()

    print(
        "Retrieved Examples:"
    )

    for index, result in enumerate(
        sorted(
            prediction["results"],
            key=lambda result: result["rrf_score"],
            reverse=True,
        ),
        start=1,
    ):

        print(
            f"{index}. "
            f"[{result['intent']}] "
            f"{result['category']} "
            f"(RRF={result['rrf_score']:.4f})"
        )

        print(
            f"   {result['text']}"
        )


if __name__ == "__main__":

    query = input(
        "Query: "
    )

    prediction = classify_intent(
        query
    )

    print_prediction(
        prediction
    )