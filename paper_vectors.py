"""Local ONNX embeddings, exact FAISS retrieval and Cross-Encoder scoring."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


DEFAULT_DENSE_MODEL = Path(__file__).resolve().parent / ".paper-models" / "multilingual-e5-small"
DEFAULT_RERANK_MODEL = DEFAULT_DENSE_MODEL.with_name("mmarco-minilm")
_MODEL_FILES = ("model.onnx", "tokenizer.json")


def model_available(directory: Path) -> bool:
    return all((directory / name).is_file() for name in _MODEL_FILES)


def _load_text_model(model_dir: Path):
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("本地检索模型需要安装 onnxruntime 和 tokenizers。") from exc
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, session, {item.name for item in session.get_inputs()}


def _model_inputs(tokenizer, names, batch: list[str] | list[tuple[str, str]]):
    import numpy as np

    encodings = tokenizer.encode_batch(batch)
    attributes = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
    return {name: np.asarray([getattr(item, attributes[name]) for item in encodings], dtype=np.int64)
            for name in names}


class E5Encoder:
    def __init__(self, model_dir: Path):
        import numpy as np
        self.np = np
        self.tokenizer, self.session, self.inputs = _load_text_model(model_dir)

    def encode(self, texts: list[str]):
        np = self.np
        inputs = _model_inputs(self.tokenizer, self.inputs, texts)
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        mask = inputs["attention_mask"][:, :, None]
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        normalized = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        return np.ascontiguousarray(normalized, dtype=np.float32)


class DenseIndex(E5Encoder):
    def __init__(self, model_dir: Path, texts: tuple[str, ...], cache_dir: Path, *,
                 previous: DenseIndex | None = None):
        try:
            import faiss
        except ImportError as exc:
            raise ValueError("混合检索需要安装 onnxruntime、tokenizers 和 faiss-cpu。") from exc

        super().__init__(model_dir)
        self.texts = texts
        vectors = self._document_vectors(model_dir, cache_dir, previous)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _document_vectors(self, model_dir: Path, cache_dir: Path, previous: DenseIndex | None):
        np = self.np
        texts = self.texts
        fingerprint = sha256(b"multilingual-e5:mean-pool:512:v1")
        for name in _MODEL_FILES:
            with (model_dir / name).open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    fingerprint.update(block)
        self.model_digest = fingerprint.digest()
        for text in texts:
            data = text.encode("utf-8")
            fingerprint.update(len(data).to_bytes(8, "big"))
            fingerprint.update(data)
        cache_file = cache_dir / f"{fingerprint.hexdigest()}.npy"
        if cache_file.is_file():
            try:
                vectors = np.load(cache_file, allow_pickle=False)
                if vectors.shape == (len(texts), 384) and vectors.dtype == np.float32 and np.isfinite(vectors).all():
                    return vectors
            except (OSError, ValueError):
                pass

        if previous is not None and previous.model_digest == self.model_digest:
            positions = {text: index for index, text in enumerate(previous.texts)}
            old_vectors = previous.index.reconstruct_n(0, len(previous.texts))
        else:
            positions = {}
            old_vectors = None
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        missing = []
        for index, value in enumerate(texts):
            if value in positions:
                vectors[index] = old_vectors[positions[value]]
            else:
                missing.append(index)
        for start in range(0, len(missing), 16):
            indices = missing[start:start + 16]
            vectors[indices] = self.encode([f"passage: {texts[index]}" for index in indices])
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, suffix=".npy", delete=False) as temp:
            path = Path(temp.name)
        try:
            np.save(path, vectors, allow_pickle=False)
            path.replace(cache_file)
        finally:
            path.unlink(missing_ok=True)
        return vectors

    def ranked(self, query: str, allowed: set[int] | None, limit: int) -> list[int]:
        vector = self.encode([f"query: {query}"])
        count = self.index.ntotal if allowed is not None else min(limit, self.index.ntotal)
        scores, indices = self.index.search(vector, count)
        return [int(index) for score, index in zip(scores[0], indices[0])
                if score >= 0.81 and (allowed is None or index in allowed)][:limit]


class CrossEncoder:
    def __init__(self, model_dir: Path):
        self.tokenizer, self.session, self.inputs = _load_text_model(model_dir)

    def score(self, queries: tuple[str, ...], passages: list[str]) -> list[float]:
        import numpy as np

        scores: list[float] = []
        for start in range(0, len(passages), 8):
            batch = passages[start:start + 8]
            pairs = [(query, passage) for query in queries for passage in batch]
            inputs = _model_inputs(self.tokenizer, self.inputs, pairs)
            logits = self.session.run(["logits"], inputs)[0]
            if logits.size != len(pairs) or not np.isfinite(logits).all():
                raise ValueError("Cross-Encoder 未返回有效的相关性分数。")
            scores.extend(logits.reshape(len(queries), len(batch)).max(axis=0).tolist())
        return scores
