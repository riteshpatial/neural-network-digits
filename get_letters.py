"""
Download the handwritten letters (EMNIST Letters, from NIST) and save them
in the same format as mnist.npz. train.py calls this when the file is missing.

The full NIST zip is 562 MB. The letters are one 36 MB stretch inside it,
so we ask the server for only those bytes. Needs curl (included in Windows 10+).
"""

import gzip
import hashlib
import struct
import subprocess
import zlib

import numpy as np

URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
BYTES = "508417157-544352067"
SHA256 = "20486e7628702c7d9a6e3b0adb18b5894d89b1a3e9f66abd76c17785d1379a72"


def unzip(raw):
    """Read the files that sit one after another in our piece of the zip."""
    files, pos = {}, 0
    while raw[pos:pos + 4] == b"PK\x03\x04":
        method, = struct.unpack_from("<H", raw, pos + 8)
        size, _, name_len, extra_len = struct.unpack_from("<IIHH", raw, pos + 18)
        start = pos + 30 + name_len + extra_len
        name = raw[pos + 30:pos + 30 + name_len].decode()
        body = raw[start:start + size]
        files[name.split("emnist-letters-")[-1]] = zlib.decompress(body, -15) if method == 8 else body
        pos = start + size
    return files


def read_idx(packed):
    """IDX format: 4 bytes of type info, the shape, then the raw numbers."""
    data = gzip.decompress(packed)
    dims = data[3]
    shape = struct.unpack_from(f">{dims}I", data, 4)
    return np.frombuffer(data, np.uint8, offset=4 + 4 * dims).reshape(shape)


def download_letters(path):
    print("Downloading EMNIST letters (about 36 MB)...")
    raw = subprocess.run(["curl", "-sS", "--fail", "-r", BYTES, URL],
                         check=True, stdout=subprocess.PIPE, timeout=600).stdout
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise SystemExit("The downloaded file is damaged. Please run again.")

    files, arrays = unzip(raw), {}
    for part in ("train", "test"):
        images = read_idx(files[f"{part}-images-idx3-ubyte.gz"])
        labels = read_idx(files[f"{part}-labels-idx1-ubyte.gz"])
        arrays[f"x_{part}"] = images.transpose(0, 2, 1)   # EMNIST images are stored sideways
        arrays[f"y_{part}"] = labels - 1                  # 1..26 becomes 0..25 (A..Z)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **arrays)
