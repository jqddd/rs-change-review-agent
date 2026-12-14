"""Freeze public test-pair manifests without reading labels for sample selection."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image
import numpy as np

from evaluation.core import digest_json, sha256_file, write_json
from scripts.prepare_valais_review import extract_member, remote_bytes


SOURCES = {
    "dsifn": ("DSIFN-CD", "EVER-Z/torchange_dsifn-cd", "5778c47e62fe767ad7c8b186871b0773f244bdc5",
              "test-00000-of-00001.parquet", "a6b05b19d9e3a166d8161951c9d43d63e5a3b282c0ad65349916a477b672c31f",
              ("t1_image", "t2_image", "change_mask"), 512),
    "sysu": ("SYSU-CD", "ericyu/SYSU_CD", "fa1aa2f7a050b015a03417b2ac45c34506c031b8",
             "test-00000-of-00003-64a36a60d556358d.parquet",
             "1e60d11416b5b6824881e227de69ecb9b79a3b2474c7472240dedb7d5c121617",
             ("imageA", "imageB", "label"), 256),
    "whu": ("WHU-CD", "Csc722Sp26Group1/CSC722_SP26_GROUP1_CHANGE_DETECTION",
            "18511f746b3c7fb11ad077077da17f9c1a1ac278", "WHU-CD256.zip",
            "1a3201a329a077af0b2c92774cdc0ba4c88d2b1b9ea4871de627f119518160ad", (), 256),
}
ROLES = ("before", "after", "label")
S2_BYTES = 10_959_772_884
S2_ARCHIVE = "https://drive.usercontent.google.com/download?id=1YAUrUp3QtZ6VMM1nSuqOjveIVO9ADOY1&export=download&confirm=t"
WHU_BYTES = 1_914_275_276
JL1_REPO = "JimmyBrocko/JL1-CD-Trees"
JL1_REVISION = "60a648583f839778ad32a51df232eb62c5b218ef"


def selected_ids(keys, count, dataset):
    order = sorted(keys, key=lambda key: digest_json(["labelled-test-v1", dataset, key]))
    if count is not None and not 0 < count <= len(order):
        raise ValueError(f"Requested {count} pairs, found {len(order)}")
    return order[:count]


def save_pair(directory, identifier, data, size, source_id):
    files, hashes, codecs = {}, {}, {}
    for role, content in zip(ROLES, data, strict=True):
        path = directory / f"{identifier}-{role}.png"
        with Image.open(BytesIO(content)) as image:
            codecs[role] = image.format
            if image.size != (size, size):
                raise ValueError(f"{identifier}: wrong {role} shape {image.size}")
            if role != "label":
                if image.mode != "RGB":
                    raise ValueError(f"{identifier}: expected RGB input")
                image.save(path)
            else:
                label = np.asarray(image)
                if label.ndim == 3 and label.shape[-1] == 3 and np.all(label == label[..., :1]):
                    label = label[..., 0]
                if label.ndim != 2 or not (np.isin(label, (0, 1)).all() or np.isin(label, (0, 255)).all()):
                    raise ValueError(f"{identifier}: unexpected binary label encoding {np.unique(label)[:15]}")
                Image.fromarray((label != 0).astype(np.uint8)).save(path)
        files[role], hashes[role] = str(path), sha256_file(path)
    return {"id": identifier, "source_id": source_id, "files": files, "sha256": hashes,
            "source_image_formats": codecs}


def parquet_samples(archive, dataset, columns, out, count, size):
    import pyarrow.parquet as pq

    reader = pq.ParquetFile(archive)
    names = reader.read(columns=["image_name"])["image_name"].to_pylist() if dataset == "dsifn" else None
    identifiers = [str(name) for name in names] if names else list(map(str, range(reader.metadata.num_rows)))
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Expected unique source image identifiers")
    keep = set(selected_ids(identifiers, count, dataset))
    rows, offset = [], 0
    for block in reader.iter_batches(batch_size=32, columns=list(columns)):
        for row in block.to_pylist():
            name = identifiers[offset]
            if name in keep:
                rows.append(save_pair(out, f"test-{offset:05d}", [row[key]["bytes"] for key in columns], size, name))
            offset += 1
    return rows, len(identifiers)


def archive_pairs(infos, parent="test"):
    pairs = {}
    roles = {"a": "before", "b": "after", "label": "label", "image1": "before", "image2": "after"}
    for info in infos:
        parts = PurePosixPath(info.filename).parts
        if len(parts) < 3 or parts[-3].lower() != parent or parts[-2].lower() not in roles:
            continue
        file = PurePosixPath(info.filename)
        if file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".bmp"}:
            continue
        key, role = file.stem, roles[parts[-2].lower()]
        group = pairs.setdefault(key, {})
        if role in group:
            raise ValueError(f"Duplicate test member for {key}/{role}")
        group[role] = info
    complete = {key: fields for key, fields in pairs.items() if set(fields) == set(ROLES)}
    if not complete or len(complete) != len(pairs):
        raise ValueError(f"Expected complete test triples, found {len(complete)}/{len(pairs)}")
    return complete


def whu_test_pairs(infos, read):
    pairs = archive_pairs(infos, parent="whu-cd256")
    by_path = {info.filename: info for info in infos}
    split_ids = {}
    for split in ("train", "val", "test"):
        info = by_path[f"WHU-CD256/list/{split}.txt"]
        entries = [PurePosixPath(name.strip()).stem for name in read(info).decode("utf-8-sig").splitlines() if name.strip()]
        if len(entries) != len(set(entries)) or not set(entries) <= pairs.keys():
            raise ValueError(f"WHU archive has a duplicate or missing ID in {split}")
        split_ids[split] = set(entries)
    if split_ids["test"] & (split_ids["train"] | split_ids["val"]):
        raise ValueError("WHU published test IDs overlap another split")
    return {key: pairs[key] for key in split_ids["test"]}


def range_zip_samples(directory, out, count, proxy, *, dataset, url, archive_bytes, size):
    tail_size = 2**22
    offset = archive_bytes - tail_size
    tail = directory / f"{dataset}-directory.bin"
    if not tail.is_file():
        tail.write_bytes(remote_bytes(url, offset, archive_bytes-1, archive_bytes, proxy))
    if tail.stat().st_size != tail_size:
        raise ValueError("Unexpected ZIP central directory range length")

    def read(info):
        return extract_member(info, info.header_offset + offset, archive_bytes, url, proxy,
                              max_member_bytes=16_000_000)

    with ZipFile(tail) as file:
        infos = file.infolist()
    pairs = whu_test_pairs(infos, read) if dataset == "whu" else archive_pairs(infos)
    keys = selected_ids(pairs, count, dataset)

    def fetch(entry):
        index, key = entry
        infos = [pairs[key][role] for role in ROLES]
        row = save_pair(out, f"test-{index:05d}", [read(info) for info in infos], size, key)
        row["archive_crc32"] = dict(zip(ROLES, (f"{info.CRC:08x}" for info in infos)))
        return row

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(fetch, enumerate(keys))), len(pairs)


def jl1_test_samples(out, count, proxy):
    import requests

    base = "https://huggingface.co"
    proxies = {"https": proxy} if proxy else None
    url = f"{base}/api/datasets/{JL1_REPO}/tree/{JL1_REVISION}/images/test"
    response = requests.get(url, params={"recursive": "true", "limit": 1000}, timeout=30, proxies=proxies)
    response.raise_for_status()
    pairs = {}
    for item in response.json():
        match = re.fullmatch(r"images/test/(A|B|label)/(test-[0-9]+|test_[0-9]+)\.png", item["path"])
        if item["type"] == "file" and match:
            pairs.setdefault(match[2], {})[match[1]] = item
    if len(pairs) != 83 or any(set(parts) != {"A", "B", "label"} for parts in pairs.values()):
        raise ValueError("Expected the author's complete 83-pair JL1-CD-Trees test split")
    cached = out.parent / "publisher-test-files"
    cached.mkdir(exist_ok=True)

    def fetch(entry):
        index, key = entry
        contents = []
        for role in ("A", "B", "label"):
            info = pairs[key][role]
            frozen = cached / f"{key}-{role}.png"
            if info["size"] > 4_000_000:
                raise ValueError("Unexpected JL1 member size")
            if frozen.is_file():
                data = frozen.read_bytes()
            else:
                image_url = f"{base}/datasets/{JL1_REPO}/resolve/{JL1_REVISION}/{info['path']}"
                with requests.get(image_url, timeout=(15, 35), proxies=proxies, stream=True) as reply:
                    reply.raise_for_status()
                    data = reply.raw.read(info["size"] + 1)
            if "lfs" in info:
                computed, expected = hashlib.sha256(data).hexdigest(), info["lfs"]["oid"]
            else:
                computed = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                expected = info["oid"]
            if len(data) != info["size"] or computed != expected:
                raise ValueError(f"JL1 release member digest mismatch: {info['path']}")
            if not frozen.is_file():
                frozen.write_bytes(data)
            contents.append(data)
        return save_pair(out, f"test-{index:05d}", contents, 512, key)

    with ThreadPoolExecutor(max_workers=10) as pool:
        return list(pool.map(fetch, enumerate(selected_ids(pairs, count, "jl1trees")))), len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=(*SOURCES, "s2looking", "jl1trees", "clcd"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--proxy")
    parser.add_argument("--archive", type=Path, help="Original CLCD ZIP with the published test split")
    args = parser.parse_args()
    dataset = args.dataset
    if dataset == "s2looking":
        name, size, default_count = "S2Looking", 1024, 48
        source = {"url": "https://github.com/S2Looking/Dataset", "archive": S2_ARCHIVE,
                  "archive_bytes": S2_BYTES, "verification": "official archive byte ranges and per-member ZIP CRC32"}
    elif dataset == "jl1trees":
        name, size, default_count = "JL1-CD-Trees", 512, None
        source = {"url": f"https://huggingface.co/datasets/{JL1_REPO}", "revision": JL1_REVISION,
                  "verification": "pinned image and annotation blob digests",
                  "split_scope": "tree-selected scenes with published general binary change labels"}
    elif dataset == "clcd":
        if args.archive is None or not args.archive.is_file():
            parser.error("CLCD requires --archive with the original 512×512 test split ZIP")
        name, size, default_count = "CLCD", 512, None
        source = {"url": "https://github.com/liumency/CropLand-CD", "archive": str(args.archive.resolve()),
                  "archive_sha256": sha256_file(args.archive), "verification": "local archive fingerprint and per-member ZIP CRC32",
                  "split_scope": "author test folder, 120 native 512 triples expected"}
    else:
        name, repository, revision, filename, expected, columns, size = SOURCES[dataset]
        default_count = {"dsifn": None, "sysu": 192, "whu": 96}[dataset]
        source = {"url": f"https://huggingface.co/datasets/{repository}", "revision": revision,
                  "archive": filename, "archive_sha256": expected, "verification": "pinned release SHA256",
                  "split_scope": "first of three published test shards" if dataset == "sysu" else "published test partition"}
    directory = ROOT / "RS-Dataset" / name
    count = args.count if args.count is not None else default_count
    out = directory / f"annotated-test-{count or 'all'}"
    out.mkdir(parents=True, exist_ok=True)
    if dataset == "s2looking":
        rows, total = range_zip_samples(directory, out, count, args.proxy, dataset=dataset,
                                       url=S2_ARCHIVE, archive_bytes=S2_BYTES, size=size)
    elif dataset == "jl1trees":
        rows, total = jl1_test_samples(out, count, args.proxy)
    elif dataset == "clcd":
        with ZipFile(args.archive) as archive:
            pairs = archive_pairs(archive.infolist())
            if len(pairs) != 120:
                raise ValueError("CLCD author test partition requires 120 complete triples")
            rows = [save_pair(out, f"test-{index:05d}", [archive.read(pairs[key][role]) for role in ROLES], size, key)
                    for index, key in enumerate(selected_ids(pairs, count, dataset))]
            total = len(pairs)
    elif dataset == "whu" and not (directory / filename).is_file():
        url = f"{source['url']}/resolve/{revision}/{filename}"
        source["verification"] = "published ZIP byte ranges and per-member CRC32; split IDs checked for overlap"
        source["publisher_archive_sha256"] = source.pop("archive_sha256")
        rows, total = range_zip_samples(directory, out, count, args.proxy, dataset=dataset,
                                       url=url, archive_bytes=WHU_BYTES, size=size)
    else:
        archive = directory / filename
        if sha256_file(archive) != expected:
            raise ValueError(f"Source SHA256 mismatch: {archive}")
        if columns:
            rows, total = parquet_samples(archive, dataset, columns, out, count, size)
        else:
            with ZipFile(archive) as file:
                pairs = whu_test_pairs(file.infolist(), file.read)
                keys = selected_ids(pairs, count, dataset)
                rows = [save_pair(out, f"test-{index:05d}", [file.read(pairs[key][role]) for role in ROLES], size, key)
                        for index, key in enumerate(keys)]
                total = len(pairs)
    duplicates = Counter((row["sha256"]["before"], row["sha256"]["after"]) for row in rows)
    task = "building_change" if dataset in {"whu", "s2looking"} else "binary_mixed_changes"
    if dataset == "jl1trees":
        task = "tree_selected_general_change_transfer_diagnostic"
    elif dataset == "clcd":
        task = "cropland_change"
    manifest = {"dataset": dataset, "task": task,
                "source": source, "split": "test", "source_pairs": total, "sample_count": len(rows),
                "duplicate_image_pairs": sum(count - 1 for count in duplicates.values()), "native_size": size,
                "sampling": "fixed source-ID hash order, independent of labels",
                "split_limit": "No new train/test overlap audit against the exact checkpoint's training files.",
                "labels": {"0": "background", "1": "dataset-defined change"}, "pairs": rows}
    write_json(out / "manifest.json", manifest)
    print(out / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
