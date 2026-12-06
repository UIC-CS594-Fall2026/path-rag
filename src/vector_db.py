import numpy as np
import pickle


class VectorDatabase:

    def __init__(self, dim):
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.metadata = []

    def _normalize(self, v):
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.clip(norm, 1e-8, None)

    def add(self, vector, meta):
        vector = self._normalize(
            np.asarray(vector, dtype=np.float32).reshape(1, -1)
        )
        self.vectors = np.vstack([self.vectors, vector])
        self.metadata.append(meta)

    def add_batch(self, vectors, metas):
        vectors = self._normalize(np.asarray(vectors, dtype=np.float32))
        self.vectors = np.vstack([self.vectors, vectors])
        self.metadata.extend(metas)

    def search(self, query, k=5):
        q = self._normalize(
            np.asarray(query, dtype=np.float32).reshape(1, -1)
        )
        scores = (self.vectors @ q.T).ravel()
        top = np.argsort(-scores)[:k]
        return [
            (int(i), float(scores[i]), self.metadata[i])
            for i in top
        ]

    def __len__(self):
        return len(self.metadata)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({
                "dim": self.dim,
                "vectors": self.vectors,
                "metadata": self.metadata
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)

        db = cls(data["dim"])
        db.vectors = data["vectors"]
        db.metadata = data["metadata"]
        return db