import numpy as np
import pytest
from lab.radiance import rum57_prompt_replay as replay
from lab.radiance import rum57_screen as screen


def test_exchange_is_same_layer_and_leaves_engine_alone():
    owners = np.array([[0, 1, 2, -1], [0, 1, 2, -1]])
    original = owners.copy()
    rows = np.array([[50, 10, 9000, 10]])
    moves = list(replay.exchanges(owners, rows, layers=[1]))
    assert len(moves) == 1
    layer, hot, cold = moves[0]
    assert layer == 1 and hot == 2 and cold in (0, 1)
    np.testing.assert_array_equal(owners, original)
    assert not list(replay.exchanges(owners, rows, lambda *_: 1, [1]))


def test_do_not_charge_hidden_helper_time_twice():
    # Helper takes 120 us, 20 of the measured 25 us wait already follows from overlap.
    x = np.array([[[[1, 100, 25, 120], [1, 98, 0, 40], [1, 99, 0, 80]]]])
    base = screen.baseline(x)
    fit = [lambda r: r * 120] * 3
    assert screen.cost(np.ones((1, 3)), fit, base) == pytest.approx(0.125)
    assert screen.cost(np.zeros((1, 3)), fit, base) == pytest.approx(0.100)


def test_combined_window_moves_with_the_slowest_helper():
    x = np.array([[[[1, 130, 5, 120], [1, 98, 0, 40], [1, 99, 0, 80]]]])
    base = screen.baseline(x, combined=True)
    fit = [lambda r: r * 120] * 3
    assert screen.cost(np.ones((1, 3)), fit, base) == pytest.approx(0.135)
    assert screen.cost(np.full((1, 3), 0.75), fit, base) == pytest.approx(0.105)


def test_snapshot_windows_reject_a_counter_reset(tmp_path):
    root = tmp_path / "R"
    heat = root / "heat"
    heat.mkdir(parents=True)
    (root / "phases.log").write_text("phase code_A 1\nend code_A 11\n")
    for i in range(13):
        np.full((128, 512), i, dtype="<u4").tofile(heat / str(i))
    first, second = replay.windows(tmp_path)["code_A"]
    assert np.all(first == 5) and np.all(second == 5)
    np.zeros((128, 512), dtype="<u4").tofile(heat / "6")
    with pytest.raises(ValueError, match="counter reset"):
        replay.windows(tmp_path)


def test_rank_keeps_protected_positions_and_breaks_ties_stably():
    counts = np.zeros((49, 512))
    counts[34, 0] = 5000
    counts[42, :2] = 100
    seed = np.arange(128 * 512, dtype="<u4")
    seed[[0, 1]] = [1, 0]
    order = replay.ranking(seed, counts).argsort()
    assert list(order[:4]) == [42 * 512, 42 * 512 + 1, 1, 0]
    assert order[34 * 512] == 34 * 512
    assert order[-1] == len(seed) - 1


def test_solo_control_uses_paired_differences_and_only_one_extension():
    from lab.radiance import rum57_solo as solo

    shipped = np.tile([50.0, 150.0], 32)
    assert solo.paired(shipped, shipped + 2) == pytest.approx((2, 2, 2, 0))
    assert solo.verdict(0.5, 0, 1.5, 64) == "pass"
    assert solo.verdict(0.501, 1, 1.5, 64) == "fail"
    assert solo.verdict(0, -0.01, 1.5, 64) == "fail"
    assert solo.verdict(0, 1, 1.6, 64) == "add 64"
    assert solo.verdict(0, 1, 1.6, 128) == "not decided"


def test_kl_blocks_weight_the_partial_block_by_rows():
    from lab.radiance import rum57_quality as quality

    # One full block plus one row. A constant delta survives every resample.
    assert quality.interval(np.full(257, 0.125)) == pytest.approx((0.125, 0.125))
    # The last row can be the only sampled block and must not be dropped.
    assert quality.interval(np.r_[np.zeros(256), 1.0]) == pytest.approx((0, 1))
