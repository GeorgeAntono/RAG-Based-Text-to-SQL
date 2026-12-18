import os
import importlib
from typing import Optional, List
import numpy as np
import numpy.typing as npt
from dotenv import load_dotenv

# Load environment variables from .env file.
load_dotenv()

class TransformerEmbeddingFunction:
    def __init__(
        self,
        model_name: str = "thenlper/gte-large",
        cache_dir: Optional[str] = None,
    ):
        try:
            from transformers import AutoModel, AutoTokenizer

            self._torch = importlib.import_module("torch")
            self._tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
            self._model = AutoModel.from_pretrained(
                model_name,
                cache_dir=cache_dir
            )

            self._device = self._torch.device(
                "cuda" if self._torch.cuda.is_available() else "cpu"
            )

            self._model.to(self._device)
            self._model.eval()
            print(f"Using device: {self._device}")
        except ImportError:
            raise ValueError(
                "The transformers and/or torch packages are not installed. "
                "Please install them with `pip install transformers torch`."
            )

    @staticmethod
    def _normalize(embeddings: npt.NDArray) -> npt.NDArray:
        norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norm[norm == 0] = 1
        return embeddings / norm

    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        Accepts a list of text strings and returns a list of normalized embeddings.
        """
        # Tokenize the input texts with padding and truncation.
        inputs = self._tokenizer(input, padding=True, truncation=True, max_length=512, return_tensors="pt")
        # Move the tokenized inputs to the device where the model is located.
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with self._torch.no_grad():
            outputs = self._model(**inputs)
        # Apply mean pooling over the token dimension.
        embeddings = outputs.last_hidden_state.mean(dim=1)
        # Normalize embeddings (L2 norm) and convert to a numpy array.
        embeddings = self._normalize(embeddings.cpu().numpy())
        return embeddings.tolist()

def get_embedding_function(model_name: str = "thenlper/gte-large") -> TransformerEmbeddingFunction:
    """
    Returns an instance of TransformerEmbeddingFunction using a cache directory specified
    in the environment variable 'CACHE_DIR' (or defaults to 'cache/').
    """
    cache_dir = os.getenv("CACHE_DIR", "../cache/")
    return TransformerEmbeddingFunction(model_name=model_name, cache_dir=cache_dir)

if __name__ == "__main__":
    embedding_fn = get_embedding_function()
    test_texts = ["Hello, world!", "Testing embeddings."]
    embeddings = embedding_fn(test_texts)
    print("Embeddings:")
    print(embeddings)
