"""Mature Synthetic Long-Context Retrieval & Division-of-Labor Benchmarks.

Provides four complementary synthetic benchmarks widely used in ICLR/NeurIPS/COLM
positional-encoding and long-context evaluations (scalable from L=256 to L=32768):

  1. PasskeyDataset           : Single-Needle Passkey Retrieval (Mohtashami & Jaggi, 2023)
  2. MQARDataset              : Multi-Query Associative Recall (Zoology, Arora et al., ICLR 2024)
  3. VariableTrackingDataset  : RULER-style Multi-Hop Pointer Chaining (Hsieh et al., COLM 2024)
  4. SelectiveCopyDataset     : Local-Order + Long-Range Selective Copy (CoPE / Mamba style)

Every dataset returns `(input_ids, targets)` where `targets` uses `IGNORE_INDEX = -100`
everywhere except the exact answer positions, enabling clean masked cross-entropy training
and exact-match / token-accuracy evaluation across arbitrary 1x -> 8x length extrapolation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


@dataclass(frozen=True)
class TaskSpec:
    name: str
    vocab_size: int
    seq_len: int
    n_samples: int
    seed: int = 42


def _make_gen(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


class PasskeyDataset(Dataset):
    """Single-Needle Passkey Retrieval under variable needle depth & distractor length.

    Token layout (vocab >= 64):
      - 0: PAD/BOS, 1: NEEDLE_START, 2: NEEDLE_END, 3: QUERY_START
      - 4..13: digit tokens (0..9)
      - 14..(vocab_size-1): distractor background tokens

    Sequence: [distractors ... NEEDLE_START d_1 ... d_k NEEDLE_END ... distractors ... QUERY_START d_1 ... d_k]
    Loss / accuracy is evaluated strictly on the k queried passkey digits.
    """

    BOS = 0
    NEEDLE_START = 1
    NEEDLE_END = 2
    QUERY_START = 3
    DIGIT_BASE = 4
    NOISE_BASE = 14

    def __init__(
        self,
        seq_len: int = 256,
        n_samples: int = 2048,
        vocab_size: int = 128,
        passkey_len: int = 4,
        depth_range: Tuple[float, float] = (0.05, 0.85),
        seed: int = 42,
    ) -> None:
        if vocab_size < 32:
            raise ValueError("PasskeyDataset requires vocab_size >= 32")
        if seq_len < 3 * passkey_len + 16:
            raise ValueError(f"seq_len={seq_len} too short for passkey_len={passkey_len}")
        self.seq_len = int(seq_len)
        self.n_samples = int(n_samples)
        self.vocab_size = int(vocab_size)
        self.passkey_len = int(passkey_len)
        self.depth_range = depth_range
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = _make_gen(self.seed * 100003 + idx)
        L = self.seq_len
        k = self.passkey_len
        seq = torch.randint(self.NOISE_BASE, self.vocab_size, (L + 1,), generator=g)
        seq[0] = self.BOS

        digits = torch.randint(0, 10, (k,), generator=g) + self.DIGIT_BASE

        # Place needle within requested depth range
        max_pos = L - 2 * k - 4
        lo = max(1, int(self.depth_range[0] * max_pos))
        hi = max(lo + 1, int(self.depth_range[1] * max_pos))
        pos = int(torch.randint(lo, hi, (1,), generator=g).item())

        seq[pos] = self.NEEDLE_START
        seq[pos + 1 : pos + 1 + k] = digits
        seq[pos + 1 + k] = self.NEEDLE_END

        # Place query at tail: input has QUERY_START + digits[:-1], target predicts digits[:]
        q_pos = L - k
        seq[q_pos] = self.QUERY_START
        seq[q_pos + 1 : q_pos + 1 + k] = digits

        inp = seq[:-1].clone()
        tgt = torch.full((L,), IGNORE_INDEX, dtype=torch.long)
        tgt[q_pos : q_pos + k] = digits
        return inp, tgt


class MQARDataset(Dataset):
    """Multi-Query Associative Recall (exact HazyResearch Zoology `multiquery_ar`, Arora et al., ICLR 2024).

    Official sequence layout:
      - Context prefix [0 .. 2K-1]: K distinct adjacent (key, val) pairs `[k_0, v_0, ..., k_{K-1}, v_{K-1}]`
      - Query region [2K .. L-1]: K queries placed at distinct positions sampled with power-law
        gap weights `p(gap) ~ gap^(-power_a)` (`power_a = 0.01`); all non-query positions hold `0`.
      - Targets: `IGNORE_INDEX` everywhere except the K query positions, where `target = v_i`
        (no answer values are leaked into query inputs).
    """

    PAD = 0

    def __init__(
        self,
        seq_len: int = 256,
        n_samples: int = 2048,
        vocab_size: int = 256,
        num_kv_pairs: int = 8,
        power_a: float = 0.01,
        seed: int = 42,
    ) -> None:
        if vocab_size < 1 + 2 * num_kv_pairs:
            raise ValueError(f"vocab_size={vocab_size} too small for num_kv_pairs={num_kv_pairs}")
        if seq_len < 3 * num_kv_pairs:
            raise ValueError(f"seq_len={seq_len} too short for num_kv_pairs={num_kv_pairs}")
        self.seq_len = int(seq_len)
        self.n_samples = int(n_samples)
        self.vocab_size = int(vocab_size)
        self.num_kv_pairs = int(num_kv_pairs)
        self.power_a = float(power_a)
        self.seed = int(seed)

        self.key_pool = (vocab_size - 1) // 2
        self.key_base = 1
        self.val_base = 1 + self.key_pool

        n_slots = self.seq_len - 2 * self.num_kv_pairs
        gaps = torch.arange(1, n_slots + 1, dtype=torch.float32)
        probs = gaps.pow(-self.power_a)
        self._slot_probs = probs / probs.sum()

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = _make_gen(self.seed * 100019 + idx)
        L = self.seq_len
        K = self.num_kv_pairs
        ctx_len = 2 * K

        keys = torch.randperm(self.key_pool, generator=g)[:K] + self.key_base
        vals = torch.randperm(self.key_pool, generator=g)[:K] + self.val_base

        inp = torch.zeros((L,), dtype=torch.long)
        inp[0:ctx_len:2] = keys
        inp[1:ctx_len:2] = vals

        q_rel = torch.multinomial(self._slot_probs, num_samples=K, replacement=False, generator=g)
        q_pos = ctx_len + q_rel
        inp[q_pos] = keys

        tgt = torch.full((L,), IGNORE_INDEX, dtype=torch.long)
        tgt[q_pos] = vals
        return inp, tgt


class VariableTrackingDataset(Dataset):
    """RULER-style Multi-Hop Variable Tracking (Hsieh et al., COLM 2024).

    Assigns a root variable `VAR_0 = VAL`, followed by `num_hops` pointer redirections
    `VAR_1 = VAR_0`, ..., `VAR_H = VAR_{H-1}` interleaved across long distractor spans
    alongside decoy chains. At the tail, queries `VAR_H` and requires predicting `VAL`.

    Tests multi-hop semantic binding without forgetting across arbitrary distractor lengths.
    """

    BOS = 0
    ASSIGN = 1
    QUERY = 2

    def __init__(
        self,
        seq_len: int = 256,
        n_samples: int = 2048,
        vocab_size: int = 256,
        num_hops: int = 3,
        num_chains: int = 3,
        seed: int = 42,
    ) -> None:
        if vocab_size < 64:
            raise ValueError("VariableTrackingDataset requires vocab_size >= 64")
        self.seq_len = int(seq_len)
        self.n_samples = int(n_samples)
        self.vocab_size = int(vocab_size)
        self.num_hops = int(num_hops)
        self.num_chains = int(num_chains)
        self.seed = int(seed)

        self.var_base = 3
        self.var_pool = max((num_hops + 1) * num_chains * 2, (vocab_size - 3) // 3)
        self.val_base = self.var_base + self.var_pool
        self.val_pool = max(num_chains * 4, (vocab_size - 3) // 4)
        self.noise_base = self.val_base + self.val_pool

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = _make_gen(self.seed * 100043 + idx)
        L = self.seq_len
        H = self.num_hops
        C = self.num_chains

        seq = torch.randint(self.noise_base, self.vocab_size, (L + 1,), generator=g)
        seq[0] = self.BOS

        total_vars = C * (H + 1)
        var_ids = (torch.randperm(self.var_pool, generator=g)[:total_vars] + self.var_base).view(C, H + 1)
        root_vals = torch.randint(0, self.val_pool, (C,), generator=g) + self.val_base

        # Build statements in topological order across interleaved chains
        stmts = []
        for hop in range(H + 1):
            chain_order = torch.randperm(C, generator=g).tolist()
            for c in chain_order:
                if hop == 0:
                    stmts.append((int(var_ids[c, 0].item()), int(root_vals[c].item())))
                else:
                    stmts.append((int(var_ids[c, hop].item()), int(var_ids[c, hop - 1].item())))

        n_stmts = len(stmts)
        usable = L - 6
        stride = max(4, usable // n_stmts)
        for s_idx, (lhs, rhs) in enumerate(stmts):
            base_p = 1 + s_idx * stride
            jitter = int(torch.randint(0, max(1, stride - 3), (1,), generator=g).item())
            p = min(base_p + jitter, L - 6)
            seq[p] = lhs
            seq[p + 1] = self.ASSIGN
            seq[p + 2] = rhs

        # Query a random chain's final variable at the tail
        target_chain = int(torch.randint(0, C, (1,), generator=g).item())
        q_var = int(var_ids[target_chain, H].item())
        ans_val = int(root_vals[target_chain].item())

        q_pos = L - 2
        seq[q_pos] = self.QUERY
        seq[q_pos + 1] = q_var
        seq[q_pos + 2] = ans_val

        inp = seq[:-1].clone()
        tgt = torch.full((L,), IGNORE_INDEX, dtype=torch.long)
        tgt[q_pos + 1] = ans_val
        return inp, tgt


class SelectiveCopyDataset(Dataset):
    """Local-Order + Long-Range Selective Copy (CoPE / Mamba style).

    Places `num_marked` marked local pairs `[MARKER, payload_tok]` scattered across distractors,
    followed by a `[COPY_START]` cue at the tail requiring the model to reproduce all
    `num_marked` payload tokens in exact order.

    Specifically tests BOTH local relative positioning (binding MARKER -> immediate next token,
    which challenges NoPE) AND long-range preservation across distractors (which challenges
    ALiBi / FoX global decay).
    """

    BOS = 0
    MARKER = 1
    COPY_START = 2
    PAYLOAD_BASE = 3

    def __init__(
        self,
        seq_len: int = 256,
        n_samples: int = 2048,
        vocab_size: int = 128,
        num_marked: int = 8,
        payload_vocab: int = 32,
        seed: int = 42,
    ) -> None:
        if vocab_size < self.PAYLOAD_BASE + payload_vocab + 16:
            raise ValueError("vocab_size too small for SelectiveCopyDataset")
        if seq_len < 3 * num_marked + 16:
            raise ValueError(f"seq_len={seq_len} too short for num_marked={num_marked}")
        self.seq_len = int(seq_len)
        self.n_samples = int(n_samples)
        self.vocab_size = int(vocab_size)
        self.num_marked = int(num_marked)
        self.payload_vocab = int(payload_vocab)
        self.noise_base = self.PAYLOAD_BASE + self.payload_vocab
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = _make_gen(self.seed * 100049 + idx)
        L = self.seq_len
        M = self.num_marked

        seq = torch.randint(self.noise_base, self.vocab_size, (L + 1,), generator=g)
        seq[0] = self.BOS

        payload = torch.randint(0, self.payload_vocab, (M,), generator=g) + self.PAYLOAD_BASE
        usable = L - M - 4
        stride = max(3, usable // M)
        for i in range(M):
            base_p = 1 + i * stride
            jitter = int(torch.randint(0, max(1, stride - 2), (1,), generator=g).item())
            p = min(base_p + jitter, L - M - 3)
            seq[p] = self.MARKER
            seq[p + 1] = payload[i]

        c_pos = L - M
        seq[c_pos] = self.COPY_START
        seq[c_pos + 1 : c_pos + 1 + M] = payload

        inp = seq[:-1].clone()
        tgt = torch.full((L,), IGNORE_INDEX, dtype=torch.long)
        tgt[c_pos : c_pos + M] = payload
        return inp, tgt


def build_synthetic_dataset(
    task: str,
    seq_len: int,
    n_samples: int,
    vocab_size: int = 256,
    seed: int = 42,
) -> Dataset:
    """Factory for all 4 synthetic retrieval / division-of-labor datasets."""
    if task == "passkey":
        return PasskeyDataset(seq_len=seq_len, n_samples=n_samples, vocab_size=vocab_size, seed=seed)
    if task == "mqar":
        return MQARDataset(seq_len=seq_len, n_samples=n_samples, vocab_size=vocab_size, seed=seed)
    if task == "var_tracking":
        return VariableTrackingDataset(seq_len=seq_len, n_samples=n_samples, vocab_size=vocab_size, seed=seed)
    if task == "selective_copy":
        return SelectiveCopyDataset(seq_len=seq_len, n_samples=n_samples, vocab_size=vocab_size, seed=seed)
    raise ValueError(f"Unknown synthetic task: {task!r}. Choose from passkey, mqar, var_tracking, selective_copy.")
