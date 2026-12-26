from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"

_model = None

def get_model():
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=MODEL_NAME)
    return _model

def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return [vector.tolist() for vector in get_model().embed(texts)]
