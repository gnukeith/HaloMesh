#!/usr/bin/env python3
"""Independent artificial-codec verifier for the D101 causal token replay.

Uses only allowed read-only Python modules from cycle/blind-code and wholly
artificial in-memory codecs. Never constructs the real codec, never reads
sources or traces, never uses network or services. Run under taskset -c 7.
"""
from __future__ import annotations

import codecs
import itertools
import struct
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

BLIND_CODE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/blind-code")
sys.path.insert(0, str(BLIND_CODE))

import analyze  # noqa: E402
import bench  # noqa: E402
import proposal  # noqa: E402
import proposer  # noqa: E402
import replay  # noqa: E402

for _module in (analyze, bench, proposal, proposer, replay):
    assert Path(_module.__file__).resolve().is_relative_to(BLIND_CODE)


class ArtificialByteCodec:
    """Byte-level vocabulary, lossy full decode, incremental UTF-8, special marker."""

    SPECIAL = 256
    MARKER = b"<|S|>"

    def __init__(self, *, encode_specials: bool = True, decode_skips_special: bool = False):
        self.token_bytes = {i: bytes([i]) for i in range(256)}
        self.token_bytes[self.SPECIAL] = self.MARKER
        self.encode_specials = encode_specials
        self.decode_skips_special = decode_skips_special
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def ordinary(self, token):
        return type(token) is int and 0 <= token < 256

    def pack(self, ids):
        return struct.pack(f"<{len(ids)}I", *ids)

    @staticmethod
    def _unpack(data):
        assert len(data) % 4 == 0
        return struct.unpack(f"<{len(data) // 4}I", data)

    def _bytes_for(self, ids):
        return b"".join(
            self.token_bytes[t]
            for t in ids
            if not (self.decode_skips_special and t == self.SPECIAL)
        )

    def call(self, op, data=b""):
        if op == b"R":
            assert data == b""
            self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
            return b""
        if op == b"I":
            raw = self._bytes_for(self._unpack(data))
            return self._decoder.decode(raw, final=False).encode("utf-8")
        raise AssertionError(f"unsupported artificial codec op {op!r}")

    def decode(self, ids):
        raw = self._bytes_for(ids)
        return raw.decode("utf-8", errors="replace").encode("utf-8")

    def encode(self, raw):
        assert isinstance(raw, bytes)
        out = []
        i = 0
        while i < len(raw):
            if self.encode_specials and raw.startswith(self.MARKER, i):
                out.append(self.SPECIAL)
                i += len(self.MARKER)
            else:
                out.append(raw[i])
                i += 1
        return tuple(out)


class ArtificialMergeCodec:
    """Greedy longest-match byte BPE with cross-boundary merge and special token."""

    BYTE_TOKENS = {0: b"a", 1: b"b", 2: b"c", 3: b"ab", 4: b"bc"}
    SPECIAL = 5
    MARKER = b"<|S|>"

    def ordinary(self, token):
        return type(token) is int and token in self.BYTE_TOKENS

    def decode(self, ids):
        raw = b"".join(self.MARKER if t == self.SPECIAL else self.BYTE_TOKENS[t] for t in ids)
        return raw.decode("utf-8", errors="replace").encode("utf-8")

    def encode(self, raw):
        table = sorted(self.BYTE_TOKENS.items(), key=lambda kv: -len(kv[1]))
        out = []
        i = 0
        while i < len(raw):
            if raw.startswith(self.MARKER, i):
                out.append(self.SPECIAL)
                i += len(self.MARKER)
                continue
            for token, text in table:
                if raw.startswith(text, i):
                    out.append(token)
                    i += len(text)
                    break
            else:
                raise AssertionError(f"unencodable artificial byte {raw[i]!r}")
        return tuple(out)


def assert_bind_result(codec, ids, draft, k, chosen):
    assert isinstance(chosen, tuple), type(chosen)
    assert 0 < len(chosen) <= k, (len(chosen), k)
    assert all(codec.ordinary(t) for t in chosen), chosen
    prefix = codec.decode(ids)
    raw = prefix + draft
    result = codec.decode(tuple(ids) + chosen)
    assert result.startswith(prefix) and len(result) > len(prefix), (ids, draft, chosen, result)
    assert raw.startswith(result), (ids, draft, chosen, result, raw)
    prefix.decode("utf-8")
    draft.decode("utf-8")
    result.decode("utf-8")
    joined = tuple(codec.encode(raw))
    assert joined[: len(ids)] == tuple(ids), (ids, draft, chosen, joined)
    assert codec.decode(joined) == raw, (ids, draft, joined, raw)
    assert all(codec.ordinary(t) for t in joined[len(ids) :]), (ids, draft, joined)


def basic_text_extension(codec, ids, draft, candidate_tokens):
    prefix = codec.decode(ids)
    raw = prefix + draft
    try:
        prefix.decode("utf-8")
        draft.decode("utf-8")
    except UnicodeDecodeError:
        return None
    for token in candidate_tokens:
        if not codec.ordinary(token):
            continue
        result = codec.decode(tuple(ids) + (token,))
        if result.startswith(prefix) and len(result) > len(prefix) and raw.startswith(result):
            return token
    return None


def audit_bind():
    byte_codec = ArtificialByteCodec(encode_specials=True)
    token_alphabet = [ord("a"), ord("b"), ord(" "), 0xC3, 0xA9, ArtificialByteCodec.SPECIAL]
    byte_alphabet = [ord("a"), ord("b"), ord(" "), 0xC3, 0xA9]
    candidates = list(range(256))
    checked = accepted = basic_rejected = 0
    byte_basic_special = byte_basic_partial = byte_basic_other = 0
    for n_ids in range(3):
        for ids in itertools.product(token_alphabet, repeat=n_ids):
            for n_draft in range(3):
                for draft_tuple in itertools.product(byte_alphabet, repeat=n_draft):
                    draft = bytes(draft_tuple)
                    for k in range(4):
                        checked += 1
                        chosen = proposal.bind(
                            ids, draft, k, byte_codec.encode, byte_codec.decode, byte_codec.ordinary
                        )
                        if chosen:
                            accepted += 1
                            assert_bind_result(byte_codec, ids, draft, k, chosen)
                        elif k and basic_text_extension(byte_codec, ids, draft, candidates):
                            basic_rejected += 1
                            raw = byte_codec.decode(ids) + draft
                            if ArtificialByteCodec.SPECIAL in ids or ArtificialByteCodec.MARKER in raw:
                                byte_basic_special += 1
                            elif any(t in (0xC3, 0xA9) for t in ids):
                                byte_basic_partial += 1
                            else:
                                byte_basic_other += 1

    merge_codec = ArtificialMergeCodec()
    merge_ids = list(range(6))
    merge_bytes = [ord("a"), ord("b"), ord("c")]
    merge_checked = merge_accepted = merge_basic_rejected = 0
    merge_basic_special = merge_basic_pure = 0
    merge_example = None
    for n_ids in range(3):
        for ids in itertools.product(merge_ids, repeat=n_ids):
            for n_draft in range(4):
                for draft_tuple in itertools.product(merge_bytes, repeat=n_draft):
                    draft = bytes(draft_tuple)
                    for k in range(5):
                        merge_checked += 1
                        chosen = proposal.bind(
                            ids, draft, k, merge_codec.encode, merge_codec.decode, merge_codec.ordinary
                        )
                        if chosen:
                            merge_accepted += 1
                            assert_bind_result(merge_codec, ids, draft, k, chosen)
                        else:
                            candidate = basic_text_extension(
                                merge_codec, ids, draft, range(5)
                            )
                            if k and candidate is not None:
                                merge_basic_rejected += 1
                                raw = merge_codec.decode(ids) + draft
                                if ArtificialMergeCodec.SPECIAL in ids or ArtificialMergeCodec.MARKER in raw:
                                    merge_basic_special += 1
                                else:
                                    merge_basic_pure += 1
                                if merge_example is None:
                                    merge_example = (ids, draft, k, candidate)

    # Explicit merge counterexample: token 0='a', token 1='b', token 3='ab'.
    merge_cross = proposal.bind(
        (0,), b"b", 1, merge_codec.encode, merge_codec.decode, merge_codec.ordinary
    )
    assert merge_cross == ()
    assert merge_codec.decode((0, 1)) == b"ab"

    # Explicit special-marker over-rejection beyond the requested horizon.
    special_horizon = proposal.bind(
        (ord("a"),),
        b"b<|S|>",
        1,
        byte_codec.encode,
        byte_codec.decode,
        byte_codec.ordinary,
    )
    assert special_horizon == ()

    # Explicit partial UTF-8 prefix: full lossy decode replaces the lead byte.
    partial_prefix = proposal.bind(
        (0xC3,), b"\xc3\xa9", 2, byte_codec.encode, byte_codec.decode, byte_codec.ordinary
    )
    assert partial_prefix == ()
    assert byte_codec.decode((0xC3,)).endswith(b"\xef\xbf\xbd")

    print(
        "bind_byte",
        f"checked={checked} accepted={accepted} empty_with_single_token_extension={basic_rejected} "
        f"breakdown_special={byte_basic_special} partial_utf8={byte_basic_partial} "
        f"other={byte_basic_other}",
    )
    print(
        "bind_merge",
        f"checked={merge_checked} accepted={merge_accepted} "
        f"empty_with_single_token_extension={merge_basic_rejected} "
        f"breakdown_special={merge_basic_special} pure_merge={merge_basic_pure} "
        f"example={merge_example}",
    )
    assert merge_basic_pure > 0
    print("bind_specials", f"merge_cross={merge_cross} special_horizon={special_horizon}")


def oracle_score(ids, records, arm, cap):
    assert len(ids) == len(records)
    n = len(ids)
    out = Counter(files=1, tokens=n)
    pos = 0
    while pos < n:
        copied, structural, raw, tc, tu, tq, tb = records[pos]
        draft = {
            "target": (),
            "copy": copied,
            "structure": structural,
            "hybrid": copied or structural,
        }[arm][:cap]
        remaining = n - pos
        hit = 0
        while hit < len(draft) and hit < remaining and draft[hit] == ids[pos + hit]:
            hit += 1
        end_cut = int(hit == remaining)
        mismatch = int(hit < len(draft) and hit < remaining)
        advanced = remaining if end_cut else hit + 1
        out["passes"] += 1
        out["offers"] += len(draft)
        out["matches"] += hit
        out["waste"] += len(draft) - hit
        out["abstain"] += int(len(draft) == 0)
        out["mismatch"] += mismatch
        out["end_cut"] += end_cut
        out["tail_unscored"] += max(0, len(draft) - remaining)
        for i in range(len(draft)):
            out[f"offered{i + 1}"] += 1
        for i in range(hit):
            out[f"matched{i + 1}"] += 1
        for i in range(hit + mismatch):
            out[f"reached{i + 1}"] += 1
        out[f"advance{advanced}"] += 1
        structured = arm == "structure" or (arm == "hybrid" and not copied)
        out["structural_call"] += int(structured)
        if structured:
            out["raw_structural"] += int(raw)
            out["bound_structural"] += int(bool(structural))
            out["structural_matches"] += hit
            out["structural_query_bind_ns"] += tq + tb
        pos += advanced
    if arm in ("copy", "hybrid"):
        out["all_prefix_copy_ns"] += sum(r[3] for r in records)
    if arm in ("structure", "hybrid"):
        out["all_update_ns"] += sum(r[4] for r in records)
    assert out["matches"] + out["passes"] - out["end_cut"] == n
    assert out["matches"] + out["waste"] == out["offers"]
    return out


def compare_score(ids, records, arm, cap):
    actual = replay.score(ids, records, arm, cap)
    expected = oracle_score(ids, records, arm, cap)
    for key in set(actual) | set(expected):
        assert actual.get(key, 0) == expected.get(key, 0), (
            ids,
            arm,
            cap,
            key,
            actual.get(key, 0),
            expected.get(key, 0),
        )
    row = dict(actual)
    row["arm"] = arm
    row["cap"] = cap
    analyze.summarize(row)


def audit_score():
    alphabet = (0, 1)
    draft_choices = [()]
    for length in (1, 2, 3):
        draft_choices.extend(itertools.product(alphabet, repeat=length))

    checked = 0
    for n in (1, 2):
        for ids in itertools.product(alphabet, repeat=n):
            for drafts in itertools.product(draft_choices, repeat=n):
                rec_copy = tuple(
                    (d, (), bool(d), 10 + i, 20 + i, 30 + i, 40 + i)
                    for i, d in enumerate(drafts)
                )
                rec_struct = tuple(
                    ((), d, bool(d), 10 + i, 20 + i, 30 + i, 40 + i)
                    for i, d in enumerate(drafts)
                )
                for cap in (0, 1, 2, 3):
                    compare_score(ids, rec_copy, "copy", cap)
                    compare_score(ids, rec_struct, "structure", cap)
                    checked += 2

    small_choices = [()] + [
        t for length in (1, 2) for t in itertools.product(alphabet, repeat=length)
    ]
    for ids in itertools.product(alphabet, repeat=3):
        for drafts in itertools.product(small_choices, repeat=3):
            rec_copy = tuple(
                (d, (), bool(d), 10 + i, 20 + i, 30 + i, 40 + i)
                for i, d in enumerate(drafts)
            )
            rec_struct = tuple(
                ((), d, bool(d), 10 + i, 20 + i, 30 + i, 40 + i)
                for i, d in enumerate(drafts)
            )
            for cap in (0, 1, 2):
                compare_score(ids, rec_copy, "copy", cap)
                compare_score(ids, rec_struct, "structure", cap)
                checked += 2

    # Hybrid curated coverage: empty and non-empty copy at each pass.
    for ids, copied, structural, cap in (
        ((0, 0, 0), (0, 0), (0,), 2),
        ((0, 0, 0), (), (0, 0), 2),
        ((0, 1, 0), (1,), (1, 0), 2),
        ((0, 1), (1,), (), 1),
        ((0, 1, 0, 1), (), (), 1),
    ):
        records = tuple(
            (copied if i == 0 else (), structural if i == 0 else (), bool(copied or structural),
             10 + i, 20 + i, 30 + i, 40 + i)
            for i in range(len(ids))
        )
        for arm in ("hybrid", "target"):
            compare_score(ids, records, arm, cap if arm == "hybrid" else 0)
            checked += 1

    # Terminal tail bias witness: n=2, final proposal has 8 matches beyond history.
    ids = (0, 0)
    records = (
        ((), (), False, 0, 0, 0, 0),
        ((0,) * 8, (), True, 50, 60, 70, 80),
    )
    tail_row = replay.score(ids, records, "copy", 8)
    assert tail_row["offers"] == 8
    assert tail_row["matches"] == 1
    assert tail_row["waste"] == 7
    assert tail_row["tail_unscored"] == 7
    assert tail_row["end_cut"] == 1
    summary = analyze.summarize(dict(tail_row, arm="copy", cap=8))
    assert tail_row["tail_unscored"] == 7 and len(summary) == 12

    print(
        "score_oracle",
        f"checked={checked} terminal_witness=offers:{tail_row['offers']},"
        f"matches:{tail_row['matches']},waste:{tail_row['waste']},"
        f"tail_unscored:{tail_row['tail_unscored']},end_cut:{tail_row['end_cut']}",
    )


def copy_oracle(prefix, ordinary, horizon=8, max_suffix=16):
    p = tuple(prefix)
    for k in range(min(len(p), max_suffix), 0, -1):
        suffix = p[-k:]
        found = None
        for start in range(len(p) - k - 1, -1, -1):
            if p[start : start + k] == suffix:
                found = start
                break
        if found is not None:
            end = found + k
            out = []
            for token in p[end : end + horizon]:
                if not ordinary(token):
                    break
                out.append(token)
            return tuple(out)
    return ()


def audit_copy():
    codec = ArtificialByteCodec()
    alphabet = (ord("a"), ord("b"), ArtificialByteCodec.SPECIAL)
    checked = 0
    for length in range(0, 7):
        for seq in itertools.product(alphabet, repeat=length):
            pred = proposer.Predictor(codec)
            for i, token in enumerate(seq):
                got = pred.copy(token)
                expected = copy_oracle(seq[: i + 1], codec.ordinary)
                assert tuple(got) == expected, (seq[: i + 1], got, expected)
                assert all(codec.ordinary(t) for t in got)
                checked += 1

    # Long self-overlap behavior in the token copy implementation.
    overlap = {}
    for period in (1, 2, 3, 10):
        pattern = tuple(97 + i for i in range(period))
        seq = (pattern * 20)[: max(40, period * 10)]
        pred = proposer.Predictor(codec)
        last = ()
        for token in seq:
            last = pred.copy(token)
        overlap[period] = (len(last), last)
    assert overlap[1][0] == 1
    assert overlap[2][0] == 2
    assert overlap[3][0] == 3
    assert overlap[10][0] == 8

    # Byte copy has the same overlapping-window behavior on long repetitions.
    byte_overlap = {}
    for period, pattern in ((1, b"a"), (2, b"ab"), (3, b"abc"), (10, bytes(range(1, 11)))):
        copy = bench.Copy()
        copy.observe(pattern * 32)
        draft = copy.propose()
        byte_overlap[period] = len(draft)
        assert len(draft) == (period if period < 16 else 16)
    print(
        "copy_oracle",
        f"checked={checked} token_long_overlap_lengths={ {k: v[0] for k, v in overlap.items()} } "
        f"byte_long_overlap_lengths={byte_overlap}",
    )


def freeze_like_driver(ids, codec):
    pred = proposer.Predictor(codec)
    frozen = [((), (), False, 0, 0, 0, 0)]
    for token in ids[:-1]:
        copied, structural, raw, tc, tu, tq, tb = pred.observe(token)
        assert len(copied) <= 8 and len(structural) <= 8
        assert all(codec.ordinary(t) for t in tuple(copied) + tuple(structural))
        frozen.append((tuple(copied), tuple(structural), raw, tc, tu, tq, tb))
    assert len(frozen) == len(ids)
    return tuple(frozen)


def audit_end_to_end_replay():
    codec = ArtificialByteCodec()
    token_alphabet = [
        ord("a"), ord("b"), ord(" "), ord("="), ord("1"), ord("\n"), 0xC3, 0xA9, ArtificialByteCodec.SPECIAL
    ]
    checked = 0
    for length in (1, 2, 3):
        for ids in itertools.product(token_alphabet, repeat=length):
            records = freeze_like_driver(ids, codec)
            for arm in ("target", "copy", "structure", "hybrid"):
                caps = (0,) if arm == "target" else (1, 3, 5, 8)
                for cap in caps:
                    compare_score(ids, records, arm, cap)
                    checked += 1
    print("end_to_end_artificial", f"score_rows_checked={checked}")


def collect_after_prefix(factory, prefix):
    observer = factory()
    last = None
    for token in prefix:
        last = observer.observe(token)
    assert last is not None
    return tuple(last[0]), tuple(last[1]), last[2]


class LeakyProposer:
    """Positive control: proposal after prefix reads the next future token."""

    def __init__(self, full_ids):
        self.full_ids = tuple(full_ids)
        self.i = 0
        self.next_token = self.full_ids[0] if self.full_ids else 0

    def observe(self, token):
        self.i += 1
        if self.i < len(self.full_ids):
            self.next_token = self.full_ids[self.i]
        return (self.next_token,), (), True, 0, 0, 0, 0


def audit_causality():
    prefixes = [
        tuple(b"alphaLong = 1\nalpha"),
        tuple(b"abab"),
    ]
    for prefix in prefixes:
        suffixes = [tuple(b"Long"), tuple(b"Zzzz"), tuple(b" ")]
        actual_sigs = []
        leaky_sigs = []
        for suffix in suffixes:
            full = prefix + suffix
            actual_sigs.append(
                collect_after_prefix(lambda: proposer.Predictor(ArtificialByteCodec()), prefix)
            )
            leaky_sigs.append(
                collect_after_prefix(lambda full=full: LeakyProposer(full), prefix)
            )
        assert len(set(actual_sigs)) == 1, actual_sigs
        assert len(set(leaky_sigs)) == len(suffixes), leaky_sigs
    print(
        "causality",
        "actual_prefix_signatures_equal=True leakage_positive_control_detected=True",
    )


def audit_dictionary_isolation():
    codec = ArtificialByteCodec()

    # Chunk boundary inside a word must still enter the dictionary once complete.
    session = proposal.Session()
    session.observe(b"alpha")
    session.observe(b"Long = 1\n")
    session.observe(b"alpha")
    assert session.propose() == b"Long"

    # A fresh Session does not inherit names from another Session.
    fresh = proposal.Session()
    fresh.observe(b"alpha")
    assert fresh.propose() == b""

    # Full Predictor reset: structure names and copy index must not leak.
    p1 = proposer.Predictor(codec)
    last1 = None
    for byte in b"alphaLong = 1\nalpha":
        last1 = p1.observe(byte)
    assert last1 is not None and last1[1], last1

    p2 = proposer.Predictor(codec)
    last2 = None
    for byte in b"alpha":
        last2 = p2.observe(byte)
    assert last2 is not None and last2[1] == (), last2

    p3 = proposer.Predictor(codec)
    for token in (ord("a"), ord("b"), ord("a"), ord("b")):
        last3 = p3.observe(token)
    assert last3 is not None and last3[0] == (ord("a"), ord("b")), last3

    p4 = proposer.Predictor(codec)
    for token in (ord("a"), ord("b")):
        last4 = p4.observe(token)
    assert last4 is not None and last4[0] == (), last4

    print("dictionary_isolation", "chunk_boundary=True reset_names=True reset_copy_index=True")


def audit_utf8_and_eof():
    codec = ArtificialByteCodec()
    pred = proposer.Predictor(codec)
    last = None
    for byte in b"alphaLong = 1\nalpha":
        last = pred.observe(byte)
    assert last is not None and last[1], last

    partial = pred.observe(0xC3)
    assert partial[2] is True  # raw Session proposal exists
    assert partial[1] == ()  # full decode has U+FFFD, so guard suppresses binding
    assert partial[0] == ()
    assert bytes(pred.text) != codec.decode(pred.prefix)

    completed = pred.observe(0xA9)
    assert completed[1] == ()  # appending U+00E9 changed the text-line suffix
    assert bytes(pred.text) == codec.decode(pred.prefix)

    # EOF: the Python Codec wrapper has no finish method and proposer never asks for F.
    assert not hasattr(replay.Codec, "finish")
    print(
        "utf8_partial",
        "before=structural_nonempty partial=raw_true_bound_empty completed=text_guard_equal_no_draft",
    )
    print("eof", "python_finish_wired=False")

    # Conditional special-decode variant: full decode omits special text while session
    # keeps prior text. A special ID in the prefix then blocks canonical encode identity.
    skip_codec = ArtificialByteCodec(decode_skips_special=True)
    skip_pred = proposer.Predictor(skip_codec)
    last = None
    for byte in b"alphaLong = 1\nalpha":
        last = skip_pred.observe(byte)
    assert last is not None and last[1], last
    after_special = skip_pred.observe(ArtificialByteCodec.SPECIAL)
    assert after_special[2] is True
    assert after_special[1] == ()
    print("special_prefix_skip_decode", "raw_true_bound_empty=True")


def audit_cost_accounting():
    ids = (0, 0, 0, 0, 0)
    records = (
        ((), (), False, 0, 0, 0, 0),
        ((0, 0, 0), (), True, 100, 200, 300, 400),
        ((), (), False, 1000, 2000, 3000, 4000),
        ((), (), False, 10000, 20000, 30000, 40000),
        ((), (), False, 100000, 200000, 300000, 400000),
    )
    row = replay.score(ids, records, "copy", 3)
    all_records_tc = sum(r[3] for r in records)
    pass_start_tc = records[0][3] + records[1][3]
    assert row["passes"] == 2
    assert row["all_prefix_copy_ns"] == all_records_tc == 111100
    assert pass_start_tc == 100

    ids2 = (0, 0)
    rec2 = (
        ((), (), False, 0, 0, 0, 0),
        ((), (0, 0), True, 50, 60, 70, 80),
    )
    cap1 = replay.score(ids2, rec2, "structure", 1)
    cap2 = replay.score(ids2, rec2, "structure", 2)
    assert cap1["offers"] == 1 and cap2["offers"] == 2
    assert cap1["structural_query_bind_ns"] == cap2["structural_query_bind_ns"] == 150
    print(
        "cost_accounting",
        f"copy_all_record_tc={all_records_tc} pass_start_only_tc={pass_start_tc} "
        f"cap1_bind_ns={cap1['structural_query_bind_ns']} cap2_bind_ns={cap2['structural_query_bind_ns']}",
    )


def main():
    audit_bind()
    audit_score()
    audit_copy()
    audit_end_to_end_replay()
    audit_causality()
    audit_dictionary_isolation()
    audit_utf8_and_eof()
    audit_cost_accounting()
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
