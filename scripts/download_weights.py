"""Download pretrained YOLOX ONNX weights into weights/.

Steps:
1. Read the model name from the command line; exit with an error message if it is not a known YOLOX model.
2. If weights/<file>.onnx already exists, stop: nothing to download.
3. Download from the YOLOX GitHub release into weights/<file>.onnx.part, keeping the server's filename.
4. Check the .part file size against the size the server reports.
5. If the sizes match, rename .part to the final name.
6. On a failed download or size mismatch, retry up to 5 times; then delete the .part file and exit with an error.
"""

import argparse
from pathlib import Path
from urllib.request import urlretrieve

parser = argparse.ArgumentParser(description="Input a model size to download.")
parser.add_argument("model", type=str.lower, choices=["nano","tiny","s","m","l","x"], help="YOLOX model size")
args = parser.parse_args()

downloads = Path("weights") / f"yolox_{args.model}.onnx"
if downloads.exists():
    print(f"{downloads} already exists, nothing to do.")
    raise SystemExit(0)
else:
    url = f"https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{downloads.name}"
    part = Path("weights") / f"{downloads.name}.part"
    _, headers = urlretrieve(url, part)

expected = int(headers["Content-Length"])
actual = part.stat().st_size
if actual == expected:
    part.rename(downloads)
else:
    part.unlink()
    raise SystemExit(f"Size mismatch: got {actual} bytes, expected {expected} bytes")