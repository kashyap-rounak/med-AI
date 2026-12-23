"""Fetch pinned upstream TorchXRayVision weights, rejecting incomplete downloads."""

import hashlib
import subprocess
from src.models.cxr import FILES, WEIGHTS

if __name__ == "__main__":
    WEIGHTS.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = WEIGHTS / name
        temp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fSL",
                "--retry",
                "3",
                "-o",
                str(temp),
                "https://github.com/mlmed/torchxrayvision/releases/download/v1/" + name,
            ],
            check=True,
        )
        with temp.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Weight mismatch for " + name)
        temp.replace(path)
