"""Подготовка и загрузка локальных моделей. Сеть доступна только команде prepare."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

SOURCES = {
    "xfeat": "https://raw.githubusercontent.com/verlab/accelerated_features/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/",
    "depth": "https://raw.githubusercontent.com/DepthAnything/Depth-Anything-V2/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/",
}
MODEL_URL = (
    "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/"
    "resolve/3bc65d4e14a6786a61acec16453c50e12bf5f338/depth_anything_v2_metric_hypersim_vits.pth"
)


def verify_models(root: Path, download: bool = False) -> None:
    """Проверяет закреплённые версии кода и весов. Не перезаписывает чужие файлы."""
    manifest = json.loads(Path(__file__).with_name("alignment_files.json").read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        path = root / name
        if not path.exists() and download:
            group, suffix = name.split("/", 1)
            url = MODEL_URL if name == "depth/model.pth" else SOURCES[group] + suffix
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with urlopen(url, timeout=120) as response, temp.open("wb") as dest:
                    shutil.copyfileobj(response, dest)
                if checksum(temp) != digest:
                    raise ValueError(f"Неверная контрольная сумма загруженного файла {name}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        if not path.is_file():
            raise FileNotFoundError(f"Нет {path}. Выполните python -m ml_app.alignment_models prepare")
        if checksum(path) != digest:
            raise ValueError(f"Не совпадает SHA-256 файла {path}. Проверьте версию и содержимое.")


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_root() -> Path:
    return Path(os.getenv("ALIGNMENT_ASSETS", Path(__file__).resolve().parents[2] / "artifacts")).resolve()


@lru_cache(maxsize=1)
def load_models():
    """Ленивая загрузка на один процесс ML. Датасет не нужен."""
    root = model_root()
    verify_models(root)
    try:
        import torch

        sys.path.extend([str(root / "depth/metric_depth"), str(root / "xfeat")])
        from depth_anything_v2.dpt import DepthAnythingV2
        from modules.xfeat import XFeat
    except ImportError as exc:
        raise RuntimeError("Проверьте зависимости ml[alignment] и ALIGNMENT_ASSETS") from exc

    torch.set_num_threads(4)
    net = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=20)
    net.load_state_dict(torch.load(root / "depth/model.pth", map_location="cpu", weights_only=True))
    weights = torch.load(root / "xfeat/weights/xfeat.pt", map_location="cpu", weights_only=True)
    return net.eval(), XFeat(weights=weights, top_k=2500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    args = parser.parse_args()
    verify_models(model_root(), download=args.action == "prepare")
    print(f"Файлы XFeat и Depth Anything проверены в {model_root()}")
