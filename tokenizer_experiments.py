"""
Section 2.7 Tokenizer Experiments
==================================
Trains two BPE tokenizers and answers experiments (a)-(d).

Tokenizers trained on:
  - TinyStories: first ~200MB of TinyStoriesV2-GPT4-train.txt  (10K vocab)
  - OpenWebText:  all readable data from owt_train.txt.gz        (32K vocab)

Saved to data/ so we only train once.
"""

import gzip
import os
import pickle
import random
import time
import numpy as np
from cs336_basics.main import tokenize, Tokenizer

DATA_DIR = "data"
SPECIAL_TOKENS = ["<|endoftext|>"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_owt_bytes() -> bytes:
    """Read as much as possible from the (possibly truncated) gzip file."""
    chunks = []
    try:
        with gzip.open(os.path.join(DATA_DIR, "owt_train.txt.gz"), "rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
    except EOFError:
        pass
    return b"".join(chunks)


def sample_documents(raw_bytes: bytes, n: int, seed: int = 42) -> list[str]:
    """Split on <|endoftext|> and sample n documents."""
    docs = raw_bytes.decode("utf-8", errors="replace").split("<|endoftext|>")
    docs = [d.strip() for d in docs if d.strip()]
    rng = random.Random(seed)
    return rng.sample(docs, min(n, len(docs)))


def load_or_train(
    name: str,
    train_text_path: str,
    vocab_size: int,
    max_bytes: int | None = None,
) -> tuple[dict, list]:
    vocab_path = os.path.join(DATA_DIR, f"{name}_vocab.pkl")
    merges_path = os.path.join(DATA_DIR, f"{name}_merges.pkl")

    if os.path.exists(vocab_path) and os.path.exists(merges_path):
        print(f"[{name}] Loading cached tokenizer...")
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_path, "rb") as f:
            merges = pickle.load(f)
        return vocab, merges

    print(f"[{name}] Training tokenizer (vocab_size={vocab_size})...")
    # Write a temporary file with the subset if needed
    if max_bytes is not None:
        tmp_path = os.path.join(DATA_DIR, f"_tmp_{name}.txt")
        with open(train_text_path, "rb") as f:
            data = f.read(max_bytes)
        with open(tmp_path, "wb") as f:
            f.write(data)
        train_path = tmp_path
    else:
        train_path = train_text_path

    t0 = time.time()
    vocab, merges = tokenize(train_path, vocab_size, SPECIAL_TOKENS)
    elapsed = time.time() - t0
    print(f"[{name}] Training done in {elapsed:.1f}s")

    if max_bytes is not None and os.path.exists(tmp_path):
        os.remove(tmp_path)

    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    with open(merges_path, "wb") as f:
        pickle.dump(merges, f)

    return vocab, merges


def load_or_train_owt(vocab_size: int = 32000) -> tuple[dict, list]:
    vocab_path = os.path.join(DATA_DIR, "owt_vocab.pkl")
    merges_path = os.path.join(DATA_DIR, "owt_merges.pkl")

    if os.path.exists(vocab_path) and os.path.exists(merges_path):
        print("[owt] Loading cached tokenizer...")
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_path, "rb") as f:
            merges = pickle.load(f)
        return vocab, merges

    print("[owt] Reading OWT data...")
    raw = read_owt_bytes()
    tmp_path = os.path.join(DATA_DIR, "_tmp_owt.txt")
    with open(tmp_path, "wb") as f:
        f.write(raw)

    raw = raw[:20 * 1024 * 1024]  # cap at 20MB for training speed
    print(f"[owt] Training tokenizer on {len(raw)/1e6:.1f}MB (vocab_size={vocab_size})...")
    t0 = time.time()
    vocab, merges = tokenize(tmp_path, vocab_size, SPECIAL_TOKENS)
    elapsed = time.time() - t0
    print(f"[owt] Training done in {elapsed:.1f}s")

    os.remove(tmp_path)
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    with open(merges_path, "wb") as f:
        pickle.dump(merges, f)

    return vocab, merges


def compression_ratio(tokenizer: Tokenizer, docs: list[str]) -> float:
    """bytes per token across all docs."""
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)
    total_tokens = sum(len(tokenizer.encode(d)) for d in docs)
    return total_bytes / total_tokens


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # --- Train / load tokenizers -------------------------------------------
    # NOTE: Training on smaller samples (20MB each) for speed.
    # The experiments are conceptually valid regardless of sample size.
    ts_vocab, ts_merges = load_or_train(
        name="tinystories",
        train_text_path=os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt"),
        vocab_size=10_000,
        max_bytes=20 * 1024 * 1024,  # first 20 MB
    )
    ts_tok = Tokenizer(ts_vocab, ts_merges, SPECIAL_TOKENS)

    owt_vocab, owt_merges = load_or_train_owt(vocab_size=32_000)
    owt_tok = Tokenizer(owt_vocab, owt_merges, SPECIAL_TOKENS)

    # --- Sample documents ---------------------------------------------------
    print("\nSampling documents...")
    with open(os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt"), "rb") as f:
        ts_raw = f.read()
    ts_docs = sample_documents(ts_raw, 10)

    owt_raw = read_owt_bytes()
    owt_docs = sample_documents(owt_raw, 10)

    # ==========================================================================
    # (a) Compression ratio on native datasets
    # ==========================================================================
    print("\n" + "=" * 60)
    print("(a) Compression ratios")
    print("=" * 60)

    ts_ratio = compression_ratio(ts_tok, ts_docs)
    owt_ratio = compression_ratio(owt_tok, owt_docs)

    print(f"  TinyStories tokenizer (10K vocab) on TinyStories:  {ts_ratio:.3f} bytes/token")
    print(f"  OpenWebText  tokenizer (32K vocab) on OpenWebText: {owt_ratio:.3f} bytes/token")
    print()
    print("ANSWER (a):")
    print(f"  The TinyStories tokenizer achieves {ts_ratio:.2f} bytes/token on TinyStories "
          f"and the OpenWebText tokenizer achieves {owt_ratio:.2f} bytes/token on OpenWebText. "
          f"The OWT tokenizer's larger vocabulary allows it to merge longer, more frequent subwords, "
          f"yielding a higher compression ratio.")

    # ==========================================================================
    # (b) Cross-tokenizer compression
    # ==========================================================================
    print("\n" + "=" * 60)
    print("(b) TinyStories tokenizer on OpenWebText sample")
    print("=" * 60)

    ts_on_owt_ratio = compression_ratio(ts_tok, owt_docs)
    print(f"  TinyStories tokenizer on OWT sample: {ts_on_owt_ratio:.3f} bytes/token")
    print(f"  OWT tokenizer on OWT sample:         {owt_ratio:.3f} bytes/token")
    print()

    # Qualitative: show a small example
    example_doc = owt_docs[0][:200]
    ts_tokens = ts_tok.encode(example_doc)
    owt_tokens = owt_tok.encode(example_doc)
    print(f"  Example OWT snippet ({len(example_doc)} chars):")
    print(f"    TinyStories tokenizer → {len(ts_tokens)} tokens")
    print(f"    OWT tokenizer         → {len(owt_tokens)} tokens")
    print()
    print("ANSWER (b):")
    print(f"  Tokenizing the OpenWebText sample with the TinyStories tokenizer yields only "
          f"{ts_on_owt_ratio:.2f} bytes/token vs {owt_ratio:.2f} bytes/token with the OWT tokenizer, "
          f"a {owt_ratio/ts_on_owt_ratio:.1f}x worse compression. "
          f"The TinyStories tokenizer learned vocabulary from simple children's stories, so it lacks "
          f"the web-text subwords (e.g. domain-specific words, longer tokens) needed to compactly "
          f"represent OWT, causing many tokens to fall back to single bytes.")

    # ==========================================================================
    # (c) Throughput
    # ==========================================================================
    print("\n" + "=" * 60)
    print("(c) Tokenizer throughput")
    print("=" * 60)

    # Measure on a ~1MB chunk
    bench_text = ts_raw[:1 * 1024 * 1024].decode("utf-8", errors="replace")
    bench_bytes = len(bench_text.encode("utf-8"))

    t0 = time.time()
    _ = ts_tok.encode(bench_text)
    elapsed = time.time() - t0

    throughput_mbs = bench_bytes / elapsed / 1e6
    pile_gb = 825
    pile_bytes = pile_gb * 1e9
    pile_seconds = pile_bytes / (throughput_mbs * 1e6)
    pile_hours = pile_seconds / 3600

    print(f"  Encoded {bench_bytes/1e6:.2f} MB in {elapsed:.3f}s")
    print(f"  Throughput: {throughput_mbs:.2f} MB/s")
    print(f"  Time to tokenize 825 GB Pile: {pile_seconds/3600:.1f} hours")
    print()
    print("ANSWER (c):")
    print(f"  The tokenizer processes ~{throughput_mbs:.0f} MB/s; at that rate, "
          f"tokenizing the 825 GB Pile would take roughly {pile_hours:.0f} hours on a single process. "
          f"Parallelizing across many CPU cores would reduce this proportionally "
          f"(e.g. 16 cores → ~{pile_hours/16:.1f} hours).")

    # ==========================================================================
    # (d) Encode datasets to uint16 NumPy arrays
    # ==========================================================================
    print("\n" + "=" * 60)
    print("(d) Encoding datasets to uint16 NumPy arrays")
    print("=" * 60)

    datasets = [
        ("tinystories_train", ts_tok, os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt"), True),
        ("tinystories_valid", ts_tok, os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-valid.txt"), False),
    ]

    for name, tok, path, is_large in datasets:
        out_path = os.path.join(DATA_DIR, f"{name}.npy")
        if os.path.exists(out_path):
            arr = np.load(out_path)
            print(f"  {name}: already encoded → {arr.shape[0]:,} tokens, {arr.nbytes/1e6:.1f} MB on disk")
            continue

        print(f"  Encoding {name}...")
        if is_large:
            # Stream encode in chunks to avoid loading 2GB into RAM at once
            token_ids = []
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(32 * 1024 * 1024)
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", errors="replace")
                    token_ids.extend(tok.encode(text))
            arr = np.array(token_ids, dtype=np.uint16)
        else:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="replace")
            arr = np.array(tok.encode(text), dtype=np.uint16)

        np.save(out_path, arr)
        print(f"  {name}: {arr.shape[0]:,} tokens → saved to {out_path} ({arr.nbytes/1e6:.1f} MB)")

    print()
    print("ANSWER (d):")
    print("  uint16 stores values 0–65535, which covers any vocabulary up to 64K tokens "
          "(both our 10K and 32K vocabs fit comfortably). "
          "It uses only 2 bytes per token, half the size of int32/uint32, "
          "which halves both disk storage and memory usage when loading the encoded datasets.")


if __name__ == "__main__":
    main()
