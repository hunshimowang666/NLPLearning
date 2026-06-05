"""
下载并抽取 Tatoeba 开放平行语料。

默认生成英文 -> 中文普通话(cmn) TSV:
    data/tatoeba_eng_cmn.tsv

运行:
    python src/prepare_tatoeba_parallel.py --max-pairs 5000

数据来源:
    https://tatoeba.org/en/downloads

Tatoeba 导出文件较大，脚本会缓存到 data/tatoeba_cache。
"""

from __future__ import annotations

import argparse
import csv
import ssl
import tarfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

import certifi


SENTENCES_URL = "https://downloads.tatoeba.org/exports/sentences.tar.bz2"
LINKS_URL = "https://downloads.tatoeba.org/exports/links.tar.bz2"


def download(
    url: str,
    destination: Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"cache hit: {destination}")
        return

    print(f"downloading: {url}")
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context) as response, destination.open("wb") as file:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            file.write(chunk)
            downloaded += len(chunk)
            if progress_callback:
                progress_callback(downloaded, total)
            if total:
                percent = downloaded * 100 / total
                print(
                    f"\r  {downloaded / 1024 / 1024:.1f}MB / {total / 1024 / 1024:.1f}MB ({percent:.1f}%)",
                    end="",
                    flush=True,
                )
            else:
                print(
                    f"\r  {downloaded / 1024 / 1024:.1f}MB downloaded",
                    end="",
                    flush=True,
                )
        print()


def first_regular_member(tar: tarfile.TarFile) -> tarfile.TarInfo:
    for member in tar:
        if member.isfile():
            return member
    raise ValueError("archive contains no regular files")


def read_language_sentences(
    archive_path: Path,
    src_lang: str,
    tgt_lang: str,
) -> tuple[dict[int, str], dict[int, str]]:
    src_sentences: dict[int, str] = {}
    tgt_sentences: dict[int, str] = {}

    print(f"reading {src_lang}/{tgt_lang} sentences from {archive_path.name}")
    with tarfile.open(archive_path, "r:bz2") as tar:
        member = first_regular_member(tar)
        stream = tar.extractfile(member)
        if stream is None:
            raise ValueError(f"cannot read {member.name}")

        text_stream = (line.decode("utf-8", errors="replace") for line in stream)
        reader = csv.reader(text_stream, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            sentence_id = int(row[0])
            lang = row[1]
            text = row[2]
            if lang == src_lang:
                src_sentences[sentence_id] = text
            elif lang == tgt_lang:
                tgt_sentences[sentence_id] = text

    print(f"{src_lang} sentences: {len(src_sentences)}")
    print(f"{tgt_lang} sentences: {len(tgt_sentences)}")
    return src_sentences, tgt_sentences


def write_parallel_pairs(
    links_archive_path: Path,
    src_sentences: dict[int, str],
    tgt_sentences: dict[int, str],
    output_path: Path,
    max_pairs: int,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    print(f"writing parallel pairs to {output_path}")
    with tarfile.open(links_archive_path, "r:bz2") as tar, output_path.open("w", encoding="utf-8", newline="") as out:
        member = first_regular_member(tar)
        stream = tar.extractfile(member)
        if stream is None:
            raise ValueError(f"cannot read {member.name}")

        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        text_stream = (line.decode("utf-8", errors="replace") for line in stream)
        reader = csv.reader(text_stream, delimiter="\t")
        seen: set[tuple[int, int]] = set()

        for row in reader:
            if len(row) < 2:
                continue
            left_id = int(row[0])
            right_id = int(row[1])

            if left_id in src_sentences and right_id in tgt_sentences:
                pair = (left_id, right_id)
                src_text = src_sentences[left_id]
                tgt_text = tgt_sentences[right_id]
            elif right_id in src_sentences and left_id in tgt_sentences:
                pair = (right_id, left_id)
                src_text = src_sentences[right_id]
                tgt_text = tgt_sentences[left_id]
            else:
                continue

            if pair in seen:
                continue
            seen.add(pair)
            writer.writerow([src_text, tgt_text])
            count += 1

            if count >= max_pairs:
                break

    print(f"pairs written: {count}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-lang", default="eng", help="Tatoeba source language code")
    parser.add_argument("--tgt-lang", default="cmn", help="Tatoeba target language code")
    parser.add_argument("--max-pairs", type=int, default=5000)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/tatoeba_cache"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    sentences_archive = args.cache_dir / "sentences.tar.bz2"
    links_archive = args.cache_dir / "links.tar.bz2"
    output = args.output or Path(f"data/tatoeba_{args.src_lang}_{args.tgt_lang}.tsv")

    download(SENTENCES_URL, sentences_archive)
    download(LINKS_URL, links_archive)
    src_sentences, tgt_sentences = read_language_sentences(
        sentences_archive,
        args.src_lang,
        args.tgt_lang,
    )
    count = write_parallel_pairs(
        links_archive,
        src_sentences,
        tgt_sentences,
        output,
        args.max_pairs,
    )
    if count == 0:
        raise SystemExit("no sentence pairs found; check language codes")

    print()
    print("next step:")
    print(f"python src/train_parallel_translator.py --corpus {output} --epochs 200 --batch-size 32 --max-pairs {count}")


if __name__ == "__main__":
    main()
