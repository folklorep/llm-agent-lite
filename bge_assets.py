"""Explicit, verified download of a pinned local encoder. Never runs on import."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path

REPO = "Xenova/bge-small-zh-v1.5"
REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
FILES = {
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
}


def directory():
    default = Path(__file__).resolve().parent / ".models" / "bge-small-zh-v1.5"
    return Path(os.getenv("BGE_MODEL_DIR") or default).expanduser().resolve()


def paths(root=None):
    return [(name, (root or directory()) / Path(name).name, digest)
            for name, digest in FILES.items()]


def available():
    return all(path.is_file() for _, path, _ in paths())


def ready():
    return available() and all(importlib.util.find_spec(name) is not None
                               for name in ("numpy", "onnxruntime", "tokenizers"))


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest() == expected


def verify(root=None):
    for _, path, expected in paths(root):
        if not valid(path, expected):
            raise RuntimeError(f"Missing or invalid {path.name}. Run python bge_assets.py")


def download():
    import requests

    root = directory()
    root.mkdir(parents=True, exist_ok=True)
    for name, path, digest in paths(root):
        if valid(path, digest):
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        print(f"Downloading {name} …", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            target = Path(tmp) / path.name
            with requests.get(url, stream=True, timeout=(15, 100)) as response:
                response.raise_for_status()
                with target.open("wb") as f:
                    for part in response.iter_content(1024 * 256):
                        f.write(part)
            if not valid(target, digest):
                raise RuntimeError(f"SHA-256 mismatch for {name}")
            target.replace(path)
    verify(root)
    print("Verified", REPO, REVISION, root)


if __name__ == "__main__":
    download()
