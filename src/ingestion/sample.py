from functools import lru_cache
import cv2
import numpy as np
import pyarrow.parquet as pq
from src.models.cxr import ROOT


@lru_cache
def sample(index=0):
    path = ROOT / "data/raw/validation.parquet"
    if not path.exists():
        raise ValueError(
            "Upload an image or run python -m scripts.chest_sample for examples."
        )
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=8, columns=["image"]))
    data = batch.column(0)[index].as_py()["bytes"]
    return cv2.cvtColor(
        cv2.imdecode(np.frombuffer(data, np.uint8), 0), cv2.COLOR_GRAY2RGB
    )
