from collections import defaultdict
import heapq
import os
from collections.abc import Iterable, Iterator, Generator
from typing import BinaryIO
from concurrent.futures import ProcessPoolExecutor
import regex as re
import pickle
from cs336_basics.llm import Transformer, softmax
import torch


class _HeapEntry:
    __slots__ = ("freq", "vb1", "vb2", "bt1", "bt2")

    def __init__(self, freq: int, vb1: bytes, vb2: bytes, bt1: int, bt2: int) -> None:
        self.freq = freq
        self.vb1 = vb1
        self.vb2 = vb2
        self.bt1 = bt1
        self.bt2 = bt2

    def __lt__(self, other: "_HeapEntry") -> bool:
        if self.freq != other.freq:
            return self.freq > other.freq
        if self.vb1 != other.vb1:
            return self.vb1 > other.vb1
        return self.vb2 > other.vb2


class PairHeap:
    def __init__(self, pairs_to_freq: dict, vocab: dict) -> None:
        self._heap: list[_HeapEntry] = []
        self._pairs_to_freq = pairs_to_freq
        self._vocab = vocab
        for (bt1, bt2), freq in pairs_to_freq.items():
            self._push(freq, bt1, bt2)

    def _push(self, freq: int, bt1: int, bt2: int) -> None:
        heapq.heappush(self._heap, _HeapEntry(freq, self._vocab[bt1], self._vocab[bt2], bt1, bt2))

    def update(self, bt1: int, bt2: int) -> None:
        freq = self._pairs_to_freq.get((bt1, bt2), 0)
        if freq > 0:
            self._push(freq, bt1, bt2)

    def pop_best(self) -> tuple[int, int] | None:
        while self._heap:
            entry = heapq.heappop(self._heap)
            if self._pairs_to_freq.get((entry.bt1, entry.bt2), 0) == entry.freq:
                return entry.bt1, entry.bt2
        return None


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def iterate_words(text: str, special_tokens: list[str]) -> Generator[str]:
    r = "|".join([re.escape(special) for special in special_tokens])
    splits = re.split(r, text) if special_tokens else [text]

    for split in splits:
        for match in re.finditer(PAT, split):
            yield match[0]


def pretokenize_chunk(args: tuple[str, list[str]]) -> defaultdict[str, int]:
    text, special_tokens = args
    counts: defaultdict[str, int] = defaultdict(int)
    for word in iterate_words(text, special_tokens):
        counts[word] += 1
    return counts


def merge_dicts(dicts: list[defaultdict[str, int]]) -> defaultdict[bytes, int]:
    result = defaultdict(int)
    for d in dicts:
        for key, value in d.items():
            bytes_key = key.encode("utf-8", errors="replace")
            result[bytes_key] += value

    return result


def pretokenize(path: str, special_tokens: list[str]) -> defaultdict[bytes, int]:
    with open(path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            chunks = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                f.seek(start)
                chunk = f.read(end - start).decode("utf-8", errors="ignore")
                chunks.append((chunk, special_tokens))

            results = list(executor.map(pretokenize_chunk, chunks))
            return merge_dicts(results)


Vocab = dict[int, bytes]

Merges = list[tuple[bytes, bytes]]


class _LinkedList:
    def __init__(self, n: int):
        self._prev = list(range(-1, n - 1))
        self._next = list(range(1, n + 1))
        self._n = n

    def are_adjacent(self, i: int, j: int) -> bool:
        return self._next[i] == j and self._prev[j] == i

    def splice_out(self, j: int) -> None:
        i, k = self._prev[j], self._next[j]
        if i >= 0:
            self._next[i] = k
        if k < self._n:
            self._prev[k] = i

    def left(self, i: int) -> int:
        return self._prev[i]

    def right(self, i: int) -> int:
        return self._next[i]

    def __iter__(self):
        i = 0
        while i < self._n:
            yield i
            i = self._next[i]


def tokenize(path: str, vocab_size: int, special_tokens: list[str]) -> tuple[Vocab, Merges]:
    words_in_bytes = pretokenize(path, special_tokens)
    print("-- Pretokenized! --")
    vocab = {i: bytes([i]) for i in range(256)}
    for special in special_tokens:
        vocab[len(vocab)] = special.encode("utf-8")

    words = [(list(word), freq) for word, freq in words_in_bytes.items()]
    merges = []
    pairs_to_freq = defaultdict(int)
    pairs_to_words = defaultdict(set)

    for word_id, (word, freq) in enumerate(words):
        for t1, t2 in zip(word, word[1:]):
            pairs_to_freq[(t1, t2)] += freq
            pairs_to_words[(t1, t2)].add(word_id)

    print("-- Seeded pairs! --")

    heap = PairHeap(pairs_to_freq, vocab)

    while len(vocab) < vocab_size:
        result = heap.pop_best()
        if result is None:
            break
        bt1, bt2 = result

        new_token_id = len(vocab)
        vocab[new_token_id] = vocab[bt1] + vocab[bt2]
        merges.append((vocab[bt1], vocab[bt2]))

        for word_id in pairs_to_words[(bt1, bt2)]:
            tokens, freq = words[word_id]
            new_tokens = []

            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and tokens[i] == bt1 and tokens[i + 1] == bt2:
                    if new_tokens:
                        left_token = new_tokens[-1]
                        pairs_to_freq[(left_token, bt1)] -= freq
                        pairs_to_freq[(left_token, new_token_id)] += freq
                        pairs_to_words[(left_token, new_token_id)].add(word_id)
                        heap.update(left_token, new_token_id)
                        heap.update(left_token, bt1)

                    if i + 2 < len(tokens):
                        right_token = tokens[i + 2]
                        pairs_to_freq[(bt2, right_token)] -= freq
                        pairs_to_freq[(new_token_id, right_token)] += freq
                        pairs_to_words[(new_token_id, right_token)].add(word_id)
                        heap.update(new_token_id, right_token)
                        heap.update(bt2, right_token)

                    new_tokens.append(new_token_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            words[word_id] = (new_tokens, freq)

        del pairs_to_words[(bt1, bt2)]
        del pairs_to_freq[(bt1, bt2)]

    return (vocab, merges)


class Tokenizer:
    def __init__(self, vocab: Vocab, merges: Merges, special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.merge_rank: dict[tuple[bytes, bytes], int] = {(bt1, bt2): i for i, (bt1, bt2) in enumerate(merges)}
        self.byte_to_token: dict[bytes, int] = {bt: token for token, bt in vocab.items()}
        sorted_specials = sorted(special_tokens or [], key=len, reverse=True)
        self.special_tokens = "|".join(re.escape(tok) for tok in sorted_specials)

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return Tokenizer(vocab, merges, special_tokens)

    def _encode_text(self, text: str) -> Iterable[int]:
        start_chunk = 0
        for special_match in re.finditer(self.special_tokens, text) if self.special_tokens else []:
            end_chunk = special_match.start()
            for match in re.finditer(PAT, text[start_chunk:end_chunk]):
                yield from self._encode_word(match.group(0))
            yield self.byte_to_token[special_match.group(0).encode("utf-8")]
            start_chunk = special_match.end()

        for match in re.finditer(PAT, text[start_chunk:]):
            yield from self._encode_word(match.group(0))

    def _encode_word(self, word_str: str) -> Iterator[int]:
        symbols: list[bytes] = [bytes([b]) for b in word_str.encode("utf-8", errors="replace")]
        n = len(symbols)
        if n == 0:
            return

        ll = _LinkedList(n)

        heap: list[tuple[int, int, int]] = []
        for i in range(n - 1):
            rank = self.merge_rank.get((symbols[i], symbols[i + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, i, i + 1))

        while heap:
            rank, i, j = heapq.heappop(heap)
            if not ll.are_adjacent(i, j) or self.merge_rank.get((symbols[i], symbols[j])) != rank:
                continue

            symbols[i] = symbols[i] + symbols[j]
            ll.splice_out(j)

            left = ll.left(i)
            if left >= 0:
                r = self.merge_rank.get((symbols[left], symbols[i]))
                if r is not None:
                    heapq.heappush(heap, (r, left, i))

            right = ll.right(i)
            if right < n:
                r = self.merge_rank.get((symbols[i], symbols[right]))
                if r is not None:
                    heapq.heappush(heap, (r, i, right))

        yield from (self.byte_to_token[symbols[i]] for i in ll)

    def encode(self, text: str) -> list[int]:
        return list(self._encode_text(text))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self._encode_text(text)

    def decode(self, ids: list[int]) -> str:
        bts = bytes([])

        for id in ids:
            bts += self.vocab[id]

        return bts.decode("utf-8", errors="replace")

    def is_eot(self, id: int) -> bool:
        return self.vocab[id] == "<|endoftext|>".encode("utf-8")


def decode(
    model: Transformer,
    tokenizer: Tokenizer,
    input: str,
    max_tokens: int | None = None,
    temperature: float = 1.0,
    top_p: float | None = None,
) -> str:
    tokens = tokenizer.encode(input)

    n = 0
    while True:
        with torch.no_grad():
            logits = model(tokens[-model.context_length :])[-1]
            probs = softmax(logits, dim=-1, temp=temperature)

        if top_p is not None:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = (cumulative_probs - sorted_probs) > top_p
            probs[sorted_indices[remove]] = 0.0
            probs = probs / probs.sum()

        next_token = int(torch.multinomial(probs, num_samples=1).item())
        if tokenizer.is_eot(next_token) or n == max_tokens:
            break

        tokens.append(int(next_token))
        n += 1

    return tokenizer.decode(tokens)
