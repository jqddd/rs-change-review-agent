"""Extract image pairs from the geographically split EPFL ValaisCD release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import struct
import sys
from zipfile import ZipFile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from evaluation.core import digest_json, sha256_file, write_json

REVISION = "dbf58176968d17c964cfda960a314b243f73ca8b"
BASE = "https://huggingface.co/datasets/EPFL-ECEO/ValaisCD"
RELEASE = {
    "val": (603524101, "709546544035a7c6158e9fe742e588a434839445b348e4cea09fadea6e10871e", "reference", "Sierre"),
    "test": (1139409214, "c1631eaef3495a88139a62f36453633f81c1f7591d9cc79663a9fe4f8213dae4", "evaluation", "Martigny"),
}
MEMBER = re.compile(r"(val|test)/(2017|2023|labels)/(\d+)\.tif")


def remote_bytes(url, start, end, size, proxy):
    import requests

    proxies = {"https": proxy} if proxy else None
    with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, proxies=proxies,
                      timeout=(15, 35), stream=True) as response:
        response.raise_for_status()
        expected = end-start+1
        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
            raise RuntimeError("Repository did not return the exact requested byte range")
        data = response.raw.read(expected+1)
    if len(data) != expected:
        raise RuntimeError("Incomplete ZIP byte range")
    return data


def extract_member(info, offset, size, url, proxy, *, max_member_bytes=2_000_000):
    if info.file_size > max_member_bytes or info.compress_size > max_member_bytes:
        raise ValueError("Unexpected ZIP member size")
    # Most local headers are short. Include a bounded header allowance so
    # one HTTP range request is enough for a patch and its CRC verification.
    blob = remote_bytes(url, offset, offset+info.compress_size+4095, size, proxy)
    header = struct.unpack("<4s5H3I2H", blob[:30])
    if header[0] != b"PK\x03\x04":
        raise ValueError("ZIP local header signature mismatch")
    name_length, extra_length = header[-2:]
    start = 30+name_length+extra_length
    if start > 4096 or blob[30:30+name_length].decode("ascii") != info.filename:
        raise ValueError("ZIP local member name or header length mismatch")
    payload = blob[start:start+info.compress_size]
    if info.compress_type == 8:
        inflater = zlib.decompressobj(-15)
        payload = inflater.decompress(payload, info.file_size+1)
        if not inflater.eof:
            raise ValueError("Incomplete or oversized compressed member")
    elif info.compress_type != 0:
        raise ValueError("Unsupported ZIP compression type")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError("ZIP member failed CRC32 verification")
    return payload


def prepare_split(split, root, count, proxy, workers, range_only=False):
    size, archive_hash, role, town = RELEASE[split]
    url = f"{BASE}/resolve/{REVISION}/{split}.zip?download=true"
    archive = root / f"{split}.zip"
    local = not range_only and archive.is_file() and archive.stat().st_size == size
    if local and sha256_file(archive) != archive_hash:
        raise ValueError(f"Complete {split} archive SHA256 differs from the release metadata")
    if local:
        with ZipFile(archive) as file:
            infos = file.infolist()
        adjust = 0
    else:
        tail_size = 2**20
        tail_path = root / f"{split}-tail.bin"
        if not tail_path.is_file() or tail_path.stat().st_size != tail_size:
            tail_path.write_bytes(remote_bytes(url, size-tail_size, size-1, size, proxy))
        with ZipFile(tail_path) as file:
            infos = file.infolist()
        adjust = size-tail_size
    members = {}
    for info in infos:
        match = MEMBER.fullmatch(info.filename)
        if match and match[1] == split:
            members.setdefault(match[3], {})[match[2]] = info
    ids = [tile for tile, parts in members.items() if set(parts) == {"2017", "2023", "labels"}]
    ids.sort(key=lambda tile: digest_json(["valaiscd-v1", split, tile]))
    if len(ids) < count:
        raise ValueError(f"Only {len(ids)} matching tuples found for {split}")
    sample_dir = root / "patches" / split
    sample_dir.mkdir(parents=True, exist_ok=True)

    def extract(tile):
        result = {"id": f"{split}-{tile}", "role": role, "source_group": town, "sha256": {}, "zip_crc32": {}}
        for source, key in (("2017", "before"), ("2023", "after"), ("labels", "label")):
            info = members[tile][source]
            raw = sample_dir / f"{tile}-{key}.tif"
            png = raw.with_suffix(".png")
            if not raw.exists() or zlib.crc32(raw.read_bytes()) != info.CRC:
                if local:
                    with ZipFile(archive) as file:
                        payload = file.read(info)
                else:
                    payload = extract_member(info, info.header_offset+adjust, size, url, proxy)
                raw.write_bytes(payload)
            try:
                with Image.open(raw) as image:
                    if image.size != (256, 256):
                        raise ValueError(f"Unexpected patch grid: {image.size}")
                    if key != "label" and image.mode != "RGB":
                        raise ValueError(f"Expected source RGB: {image.mode}")
                    image.save(png)
            except OSError as exc:
                raise ValueError(f"Cannot decode {info.filename}") from exc
            result[key] = str(png.resolve())
            result["sha256"][key] = sha256_file(png)
            result["zip_crc32"][key] = f"{info.CRC:08x}"
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        samples = list(pool.map(extract, ids[:count]))
    return samples, {"name": split, "role": role, "source_group": town, "url": url,
                     "archive_sha256_from_publisher": archive_hash,
                     "whole_archive_verified": local, "archive_size": size, "available_pairs": len(ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"RS-Dataset/ValaisCD")
    parser.add_argument("--reference", type=int, default=24)
    parser.add_argument("--evaluation", type=int, default=128)
    parser.add_argument("--proxy")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--range-only", action="store_true",
                        help="Use revision-pinned byte ranges and per-member CRC even when a full local archive exists")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 8 <= args.reference <= 1000 or not 8 <= args.evaluation <= 1000:
        parser.error("Select 1..12 workers and 8..1000 patches per split")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    samples, splits = [], []
    for name, count in (("val", args.reference), ("test", args.evaluation)):
        selected, split = prepare_split(name, root, count, args.proxy, args.workers, args.range_only)
        samples.extend(selected)
        splits.append(split)
        print(f"Verified {len(selected)} image pairs from {split['source_group']}", flush=True)
    index = {"dataset_id": "valaiscd", "source": BASE, "revision": REVISION,
             "split_scope": "publisher raw/unpruned validation and test archives; geographic holdout",
             "sample_policy": "deterministic hash order, selection independent of labels",
             "splits": splits, "samples": samples}
    write_json(root/"pair-index.json", index)


if __name__ == "__main__":
    main()
