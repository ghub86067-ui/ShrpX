"""Byte-level BPE tokenizer, written from scratch."""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import regex as re

PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
N_BYTES = 256
SPECIALS = ("<pad>", "<bos>", "<eos>")


class BPETokenizer:
    def __init__(self, merges=None, vocab_size=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.ranks = {p: i for i, p in enumerate(self.merges)}
        self.vocab_bytes = {i: bytes([i]) for i in range(N_BYTES)}
        for k, (a, b) in enumerate(self.merges):
            self.vocab_bytes[N_BYTES + k] = self.vocab_bytes[a] + self.vocab_bytes[b]
        base = N_BYTES + len(self.merges)
        self.pad_id, self.bos_id, self.eos_id = base, base + 1, base + 2
        self.vocab_size = vocab_size or base + len(SPECIALS)

    def __len__(self):
        return self.vocab_size

    @classmethod
    def train(cls, text, vocab_size, verbose=True):
        n_merges = vocab_size - N_BYTES - len(SPECIALS)
        if n_merges < 1:
            raise ValueError("vocab_size too small")
        chunks = re.findall(PAT, text)
        if not chunks:
            raise ValueError("empty training text")
        counts = {}
        for ch in chunks:
            counts[ch] = counts.get(ch, 0) + 1
        words = [list(ch.encode("utf-8")) for ch in counts]
        freqs = list(counts.values())
        pc, where, heap = {}, {}, []

        def remove_word(wi):
            seq, f = words[wi], freqs[wi]
            seen = set()
            for p in zip(seq, seq[1:]):
                pc[p] -= f
                seen.add(p)
            for p in seen:
                if pc.get(p, 0) <= 0:
                    pc.pop(p, None)
                    where.pop(p, None)
                else:
                    where[p].discard(wi)

        def add_word(wi):
            seq, f = words[wi], freqs[wi]
            seen = set()
            for p in zip(seq, seq[1:]):
                pc[p] = pc.get(p, 0) + f
                where.setdefault(p, set()).add(wi)
                seen.add(p)
            for p in seen:
                heapq.heappush(heap, (-pc[p], p[0], p[1]))

        for wi in range(len(words)):
            add_word(wi)

        merges = []
        while len(merges) < n_merges and heap:
            if len(heap) > 400000:
                heap = [(-c, x, y) for (x, y), c in pc.items()]
                heapq.heapify(heap)
            neg, a, b = heapq.heappop(heap)
            cnt = pc.get((a, b), 0)
            if -neg != cnt or cnt < 2:
                continue
            new_id = N_BYTES + len(merges)
            for wi in list(where.get((a, b), ())):
                remove_word(wi)
                seq = words[wi]
                out, i = [], 0
                while i < len(seq):
                    if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                words[wi] = out
                add_word(wi)
            merges.append((a, b))
            if verbose and len(merges) % 500 == 0:
                print(f"  merges {len(merges)}/{n_merges}  freq={cnt}")
        if verbose:
            print(f"  done: {len(merges)} merges, vocab={N_BYTES + len(merges) + len(SPECIALS)}")
        return cls(merges=merges)

    def _merge_chunk(self, ids):
        while len(ids) > 1:
            best, best_r = None, None
            for p in zip(ids, ids[1:]):
                r = self.ranks.get(p)
                if r is not None and (best_r is None or r < best_r):
                    best, best_r = p, r
            if best is None:
                break
            a, b = best
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(N_BYTES + self.ranks[best])
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [self.bos_id] if add_bos else []
        for ch in re.findall(PAT, text):
            ids.extend(self._merge_chunk(list(ch.encode("utf-8"))))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        buf = b"".join(self.vocab_bytes.get(int(i), b"") for i in ids)
        return buf.decode("utf-8", errors="replace")

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps({"vocab_size": self.vocab_size, "merges": self.merges}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(merges=d["merges"], vocab_size=d["vocab_size"])
