"""Fetch only the first 1,000 records in each split of the pinned ChestMNIST-224 mirror."""

from pathlib import Path
import subprocess
import pyarrow.parquet as pq
import pyarrow as pa

REV = "f61b532bf84207104275b57eed230f3be0cc1ca9"
DATA = Path("data/raw")


def fetch(split, size):
    url = f"https://huggingface.co/datasets/danjacobellis/chestmnist_224/resolve/{REV}/data/{split}-00000-of-00001.parquet"

    def part(a, b):
        data = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "-r", f"{a}-{b}", url]
        )
        if len(data) != b - a + 1:
            raise ValueError("Range request failed")
        return data

    tail = part(size - 131072, size - 1)
    meta = pq.read_metadata(pa.BufferReader(tail))
    end = meta.row_group(10).column(0).dictionary_page_offset
    prefix = part(0, end - 1)
    table = pq.ParquetFile(pa.BufferReader(prefix + tail)).read_row_groups(range(10))
    assert len(table) == 1000
    pq.write_table(table, DATA / f"{split}.parquet")
    print(split, table["path"][0], table["label"][0], flush=True)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    fetch("validation", 209604525)
    fetch("test", 419532398)
