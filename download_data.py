"""
Download the TinyShakespeare corpus (~1.1 MB) into data/.

It is small enough to train on a laptop in minutes, which is all we need to check
that a scaled-down GPT actually learns. Run once:

    uv run python download_data.py
"""
import argparse
import os
import urllib.request

DATASETS = {
    # All of Shakespeare's plays concatenated, from Karpathy's char-rnn repo.
    "tinyshakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


def download(name, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.txt")
    if os.path.exists(path):
        print(f"{path} already exists, skipping download")
        return path
    url = DATASETS[name]
    print(f"Downloading {name} from {url} ...")
    urllib.request.urlretrieve(url, path)
    print(f"Saved {os.path.getsize(path) / 1e6:.2f} MB to {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="tinyshakespeare", choices=DATASETS.keys())
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()
    download(args.dataset, args.out_dir)
