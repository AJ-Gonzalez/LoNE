"""Cache wiring: the mlock span must cover exactly the array's page-aligned range."""

import os
import sys

import numpy as np
import pytest


def test_wire_pages_covers_the_array():
    if sys.platform != "darwin":
        pytest.skip("mlock cache wiring is macOS-only")
    from lone.runtime import _wire_pages

    page = os.sysconf("SC_PAGE_SIZE")
    arr = np.ones(3 * page + 17, dtype=np.uint8)
    span = _wire_pages(arr)
    assert span is not None, "mlock refused a small array"
    start, length = span
    assert start % page == 0 and length % page == 0
    assert start <= arr.ctypes.data
    assert start + length >= arr.ctypes.data + arr.nbytes
    assert length - arr.nbytes < page, "span must not extend past one trailing page"


def test_wire_pages_is_unavailable_off_darwin(monkeypatch):
    import lone.runtime as runtime

    monkeypatch.setattr(runtime.sys, "platform", "linux")
    assert runtime._wire_pages(np.zeros(16, dtype=np.uint8)) is None


def test_store_wraps_a_ring_buffer():
    from lone.runtime import LoneModel

    cache = {0: np.zeros((1, 2, 4, 3), dtype=np.float16)}
    new = np.arange(2 * 3 * 3, dtype=np.float16).reshape(2, 3, 3)
    LoneModel._store(cache, 0, new, pos=2, seq=3)  # absolute 2,3,4 -> rows 2,3,0
    assert cache[0][0, :, 2].tolist() == new[:, 0].tolist()
    assert cache[0][0, :, 3].tolist() == new[:, 1].tolist()
    assert cache[0][0, :, 0].tolist() == new[:, 2].tolist()
    assert cache[0][0, :, 1].tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_store_keeps_only_the_last_rows_when_seq_exceeds_the_ring():
    from lone.runtime import LoneModel

    cache = {0: np.zeros((1, 1, 3, 2), dtype=np.float16)}
    new = np.arange(5 * 2, dtype=np.float16).reshape(1, 5, 2)
    LoneModel._store(cache, 0, new, pos=0, seq=5)  # absolute 2,3,4 survive at rows 2,0,1
    assert cache[0][0, 0, 2].tolist() == new[0, 2].tolist()
    assert cache[0][0, 0, 0].tolist() == new[0, 3].tolist()
    assert cache[0][0, 0, 1].tolist() == new[0, 4].tolist()


class _StaticHead:
    """A Core ML head stand-in: fixed row count, rows independent, logits echo the row."""

    def __init__(self, seq: int, calls: list):
        self.seq = seq
        self.calls = calls

    def predict(self, feed):
        hidden = feed["hidden"]
        assert hidden.shape[1] == self.seq, f"head got {hidden.shape[1]} rows, wants {self.seq}"
        self.calls.append(hidden.shape)
        logits = np.zeros((1, self.seq, 2), dtype=np.float16)
        logits[..., 0] = hidden[..., 0]
        logits[..., 1] = hidden[..., 1]
        return {"logits": logits}


def _stub_model(head_seq: int, calls: list):
    from lone.runtime import LoneModel

    model = LoneModel.__new__(LoneModel)  # no Core ML, no bundle
    model.head_seq = head_seq
    model._heads = [_StaticHead(head_seq, calls)]
    model._head_ranges = [(0, 2)]
    return model


@pytest.mark.parametrize("head_seq, rows", [(1, 5), (4, 8), (4, 6), (4, 2), (4, 1)])
def test_logits_all_slices_long_and_pads_short_to_the_head_shape(head_seq, rows):
    """A prefill pass can be longer than the 1-row head; the rows must stay in order.

    Before the fix a 64-row prefill output went to the 1-row head unchanged (issue #5), and a
    2-row input to a 4-row head returned two copies of the last row.
    """
    calls = []
    model = _stub_model(head_seq, calls)
    hidden = np.arange(rows * 4, dtype=np.float16).reshape(1, rows, 4)
    out = model._logits_all(hidden)
    assert out.shape == (rows, 2)
    np.testing.assert_array_equal(out[:, 0], hidden[0, :, 0])
    np.testing.assert_array_equal(out[:, 1], hidden[0, :, 1])
    assert [c[1] for c in calls] == [head_seq] * -(-rows // head_seq)


@pytest.mark.parametrize("head_seq", [1, 4])
def test_logits_reads_only_the_last_row(head_seq):
    """Sampling needs one row, so a full prefill pass costs one head call, not `prefill_len`."""
    calls = []
    model = _stub_model(head_seq, calls)
    model._hidden = np.arange(8 * 4, dtype=np.float16).reshape(1, 8, 4)
    out = model._logits()
    assert calls == [(1, head_seq, 4)]
    np.testing.assert_array_equal(out, model._hidden[0, -1, :2])
