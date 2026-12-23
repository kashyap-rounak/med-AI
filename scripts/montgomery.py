"""Download the pinned NLM Montgomery images and manual masks for local evaluation."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

REPO = "Famatsu123/montgomery-shenzhen-tuberculosis-cxr"
REV = "4f02780016fe097c1f0919b14909ef50f261d5d1"
ROOT = Path("data/raw/montgomery") / REV
FOLDERS = ("CXR_png", "ManualMask/leftMask", "ManualMask/rightMask")


def curl(url):
    return subprocess.check_output(
        ["curl", "-fsSL", "--max-time", "90", "--retry", "2", url]
    )


def download(path):
    target = ROOT / path
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(".part")
    temp.write_bytes(
        curl(
            f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/MontgomerySet/{path}"
        )
    )
    with Image.open(temp) as image:
        image.verify()
    temp.replace(target)


if __name__ == "__main__":
    info = json.loads(
        curl(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}")
    )
    names = sorted(
        Path(s["rfilename"]).name
        for s in info["siblings"]
        if s["rfilename"].startswith("MontgomerySet/CXR_png/MCUCXR_")
        and s["rfilename"].endswith(".png")
    )
    if len(set(names)) != 138:
        raise ValueError("Unexpected Montgomery inventory")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "inventory.json").write_text(json.dumps(names))
    with ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(
            pool.map(
                download, (f"{folder}/{name}" for name in names for folder in FOLDERS)
            )
        ):
            if i % 30 == 0:
                print(i, flush=True)
