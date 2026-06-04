"""
下载并抽取 OPUS OpenSubtitles 英中大平行语料。

默认使用:
    OPUS-OpenSubtitles v2024 / Moses / en-zh_CN

运行:
    python src/prepare_opus_parallel.py --max-pairs 500000

输出:
    data/opus_opensubtitles_en_zh_cn_500k.tsv

注意:
    压缩包约 594MB，解压读取时会产生较大磁盘和 CPU 压力。
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path

from prepare_tatoeba_parallel import download


OPUS_OPENSUBTITLES_URL = (
    "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/moses/en-zh_CN.txt.zip"
)


def choose_member(zip_file: zipfile.ZipFile, suffix: str) -> str:
    candidates = [
        name for name in zip_file.namelist()
        if name.endswith(suffix) and not name.endswith(".xml")
    ]
    if not candidates:
        raise ValueError(f"zip archive has no member ending with {suffix}")
    return candidates[0]


def valid_pair(src: str, tgt: str, max_src_chars: int, max_tgt_chars: int) -> bool:
    if not src or not tgt:
        return False
    if len(src) > max_src_chars or len(tgt) > max_tgt_chars:
        return False
    return True


def extract_moses_zip(
    archive_path: Path,
    output_path: Path,
    max_pairs: int,
    max_src_chars: int,
    max_tgt_chars: int,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    print(f"extracting OPUS pairs to {output_path}")
    with zipfile.ZipFile(archive_path) as zip_file:
        src_member = choose_member(zip_file, ".en")
        tgt_member = choose_member(zip_file, ".zh_CN")
        print(f"source member: {src_member}")
        print(f"target member: {tgt_member}")

        with (
            zip_file.open(src_member) as src_file,
            zip_file.open(tgt_member) as tgt_file,
            output_path.open("w", encoding="utf-8", newline="") as out,
        ):
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")

            for src_bytes, tgt_bytes in zip(src_file, tgt_file):
                src = src_bytes.decode("utf-8", errors="replace").strip()
                tgt = tgt_bytes.decode("utf-8", errors="replace").strip()
                if not valid_pair(src, tgt, max_src_chars, max_tgt_chars):
                    continue

                writer.writerow([src, tgt])
                count += 1
                if count % 50000 == 0:
                    print(f"  wrote {count} pairs")
                if count >= max_pairs:
                    break

    print(f"pairs written: {count}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pairs", type=int, default=500000)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/opus_cache"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/opus_opensubtitles_en_zh_cn_500k.tsv"),
    )
    parser.add_argument("--max-src-chars", type=int, default=180)
    parser.add_argument("--max-tgt-chars", type=int, default=120)
    args = parser.parse_args()

    archive_path = args.cache_dir / "OPUS-OpenSubtitles-v2024-en-zh_CN.txt.zip"
    download(OPUS_OPENSUBTITLES_URL, archive_path)
    count = extract_moses_zip(
        archive_path,
        args.output,
        args.max_pairs,
        args.max_src_chars,
        args.max_tgt_chars,
    )

    print()
    print("next step:")
    print(
        "python src/train_parallel_translator.py "
        f"--corpus {args.output} --epochs 10 --batch-size 64 --max-pairs {count} "
        "--save models/opus_opensubtitles_en_zh_cn_500k.pt"
    )


if __name__ == "__main__":
    main()
