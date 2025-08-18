import numpy as np

class SentEncoder:
    def __init__(self):
        self.ok = False
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.ok = True
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer(stop_words="english")

    def encode(self, texts):
        if self.ok:
            return self.model.encode(texts, normalize_embeddings=True)
        X = self.tfidf.fit_transform(texts)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        return X.toarray()

def cosine(a,b):
    return float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-9))

# Singleton-ish encoder
_SENT_ENCODER = None
def get_encoder() -> SentEncoder:
    global _SENT_ENCODER
    if _SENT_ENCODER is None:
        _SENT_ENCODER = SentEncoder()
    return _SENT_ENCODER
