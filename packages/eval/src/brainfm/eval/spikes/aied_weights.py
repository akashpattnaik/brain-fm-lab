"""Turn the published AiED checkpoint into a plain state dict without running its pickle.

``model_aied.pt`` is a whole model pickled in PyTorch's legacy format, which ``weights_only``
loading rejects. Here every class named in the file resolves to an inert stand-in; any other
name is refused.
"""

import hashlib
import pickle
import urllib.request
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

COMMIT = "cfa17cc656bc2b12214285d26aaa53488bbc72de"
URL = f"https://raw.githubusercontent.com/ecoglab/aied/{COMMIT}/model_aied.pt"
SHA256 = "b60dd6555a756f72e9a83e7e05ae76dd935a7997f1bbcc425ba2340bbff6419c"
_MAGIC = 0x1950A86A20F9469CFC6C
_MODULES = {
    "torchvision.models.resnet": ("ResNet", "BasicBlock"),
    "torch.nn.modules.activation": ("ReLU",),
    "torch.nn.modules.batchnorm": ("BatchNorm2d",),
    "torch.nn.modules.container": ("Sequential",),
    "torch.nn.modules.conv": ("Conv2d",),
    "torch.nn.modules.linear": ("Linear",),
    "torch.nn.modules.pooling": ("AdaptiveAvgPool2d", "MaxPool2d"),
}
_DTYPES = {"FloatStorage": np.float32, "LongStorage": np.int64}


class _Module:
    """Stand-in for every nn.Module class: it only receives the pickled attributes."""


class _Tensor:
    def __init__(self, storage, offset, size, stride, *_):
        self.key, self.offset, self.size, self.stride = storage, offset, size, stride


def _parameter(tensor, *_):
    return tensor


class _Unpickler(pickle.Unpickler):
    def __init__(self, file, storages):
        super().__init__(file, encoding="utf-8")
        self.storages = storages

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("__builtin__", "set"):  # written by newer torch versions
            return set
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _Tensor
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return _parameter
        if module == "torch" and name in _DTYPES:
            return name
        if name in _MODULES.get(module, ()):
            return _Module
        raise pickle.UnpicklingError(f"refusing {module}.{name}")

    def persistent_load(self, pid):
        if pid[0] == "module":  # (tag, class, source file, source text): keep the class stub
            return pid[1]
        if pid[0] == "storage":
            _, kind, key, _, numel, *_ = pid
            self.storages[key] = (_DTYPES[kind], numel)
            return key
        raise pickle.UnpicklingError(f"unknown persistent id {pid[0]!r}")


def read_legacy(path: Path) -> tuple[dict[str, torch.Tensor], bool]:
    """Return (state dict, training flag) from a legacy full-model checkpoint."""
    storages: dict = {}
    with open(path, "rb") as f:

        def load():
            return _Unpickler(f, storages).load()

        if load() != _MAGIC:
            raise ValueError("not a legacy torch checkpoint")
        load(), load()  # protocol version, system info
        root = load()
        data = {}
        for key in load():  # storage keys, in file order
            dtype, numel = storages[key]
            if int.from_bytes(f.read(8), "little") != numel:
                raise ValueError("storage size mismatch")
            data[key] = np.frombuffer(f.read(numel * dtype().itemsize), dtype=dtype)

    state = {}

    def walk(module, prefix):
        for group in ("_parameters", "_buffers"):
            for name, t in getattr(module, group, {}).items():
                if t is None:
                    continue
                size = int(np.prod(t.size))
                flat = data[t.key][t.offset : t.offset + size]
                contiguous = np.cumprod((1, *t.size[:0:-1]))[::-1]
                if size and tuple(t.stride) != tuple(contiguous[: len(t.size)]):
                    raise ValueError("non-contiguous tensor")
                state[prefix + name] = torch.from_numpy(flat.reshape(t.size).copy())
        for name, child in getattr(module, "_modules", {}).items():
            walk(child, f"{prefix}{name}.")

    walk(root, "")
    return state, bool(root.training)


def fetch(directory: Path) -> Path:
    """Download the checkpoint if absent and check its hash."""
    path = Path(directory) / "model_aied.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} does not match the pinned AiED checkpoint")
    return path
