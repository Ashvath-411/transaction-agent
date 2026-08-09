from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Pinned to CPU deliberately, not left to auto-detect: SentenceTransformer
# defaults to CUDA whenever torch.cuda.is_available(), which silently put
# this small model on the GPU the moment a CUDA-enabled torch build was
# installed for MODEL_BACKEND=qwen (agents/backends/qwen_llm.py) -- and
# then competed with Qwen's own 4-bit model for the same 6GB of VRAM,
# causing a reproducible CUDA OOM whenever both needed to run in the same
# turn. bge-small is cheap enough that CPU inference costs a few ms,
# negligible next to Qwen's multi-second GPU calls -- there is no real
# latency reason for this to ever be on the GPU, only Qwen needs it.
_model = SentenceTransformer(
    MODEL_NAME,
    device="cpu",
)


def generate_embeddings(
    texts: list[str],
) -> list[list[float]]:
    """
    Generate normalized dense embeddings for multiple texts.
    """

    embeddings = _model.encode(
        texts,
        normalize_embeddings=True,
    )

    return embeddings.tolist()

def generate_embedding(
    text: str,
) -> list[float]:
    """
    Generate a normalized dense embedding.
    """

    return generate_embeddings(
        [text]
    )[0]