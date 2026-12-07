"""Locate locally available models under sft/models."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"


def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def model_is_complete(path):
    path = Path(path)
    if not (path / "config.json").is_file():
        return False
    if not list(path.glob("*.safetensors")) and not list(path.glob("*.bin")):
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        return all((path / shard).is_file() for shard in shards)
    return True


def list_local_models():
    if not MODELS_DIR.is_dir():
        return []
    return sorted(
        (path for path in MODELS_DIR.iterdir() if path.is_dir() and model_is_complete(path)),
        key=lambda path: path.name.lower(),
    )


def resolve_model_path(llm, model_path=None):
    if model_path:
        path = Path(model_path).expanduser()
        if not model_is_complete(path):
            raise SystemExit(f"模型不存在或不完整：{path}")
        return str(path)

    candidates = list_local_models()
    if not candidates:
        raise SystemExit(
            f"在 {MODELS_DIR} 下没有找到模型。\n"
            f"请把模型放到 {MODELS_DIR / '<模型名>'}/（需包含 config.json 和权重文件）后重试。"
        )

    key = _normalize(llm or "")
    matches = [path for path in candidates if key and key in _normalize(path.name)]
    if len(matches) != 1:
        available = ", ".join(path.name for path in candidates)
        raise SystemExit(
            f"没有找到与 --llm {llm!r} 匹配的模型。\n可用模型：{available}\n"
            f"请把模型放到 {MODELS_DIR / '<模型名>'}/，或显式传入 --model_path。"
        )
    chosen = matches[0]
    print(f"[model] 使用 {chosen}", flush=True)
    return str(chosen)
