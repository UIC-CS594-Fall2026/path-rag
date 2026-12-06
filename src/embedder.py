import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

import config


def _l2_normalize(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-8, None)


class PLIPEmbedder:

    def __init__(self, model_name=config.PLIP_MODEL, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading PLIP ({model_name}) on {self.device} ...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def encode_images(self, images, batch_size=32):
        out = []
        for start in range(0, len(images), batch_size):
            batch = [img.convert("RGB") for img in images[start:start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(**inputs)
            out.append(feats.cpu().numpy())
        return _l2_normalize(np.vstack(out).astype(np.float32))

    @torch.no_grad()
    def encode_texts(self, texts, batch_size=32):
        out = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = self.processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(self.device)
            feats = self.model.get_text_features(**inputs)
            out.append(feats.cpu().numpy())
        return _l2_normalize(np.vstack(out).astype(np.float32))

    def encode_image(self, image):
        return self.encode_images([image])[0]

    def encode_text(self, text):
        return self.encode_texts([text])[0]


if __name__ == "__main__":
    emb = PLIPEmbedder()
    texts = [
        "liver tissue showing fatty change and steatosis",
        "hepatic steatosis with fatty degeneration of hepatocytes",
        "normal lung alveoli with clear air spaces",
    ]
    V = emb.encode_texts(texts)
    cos = lambda a, b: float(np.dot(a, b))
    print("related   (0 vs 1):", round(cos(V[0], V[1]), 3))
    print("unrelated (0 vs 2):", round(cos(V[0], V[2]), 3))