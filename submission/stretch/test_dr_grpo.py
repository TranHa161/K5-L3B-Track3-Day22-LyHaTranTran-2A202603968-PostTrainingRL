"""Test cho bonus S4 với ví dụ tính tay. Chạy: python -m pytest submission/stretch -q

Ví dụ 1 · advantage, nhóm [1, 0, 0, 1], G = 4.
    mean = 0,5; std mẫu = sqrt(((0,5²)·4)/3) = sqrt(1/3) ≈ 0,57735.
    GRPO:     (1 - 0,5) / (0,57735 + 1e-4) ≈ +0,865875; (0 - 0,5)/... ≈ -0,865875
    Dr. GRPO: +0,5 và -0,5 (không chia std).

Ví dụ 2 · thiên lệch độ khó, nhóm dễ [1, 1, 1, 0] so với nhóm vừa [1, 1, 0, 0].
    Nhóm dễ: mean 0,75, std = sqrt((3·0,25² + 0,75²)/3) = sqrt(0,25) = 0,5.
        GRPO: mẫu sai -0,75/0,5001 ≈ -1,49970; mẫu đúng 0,25/0,5001 ≈ +0,49990.
        Dr. GRPO: -0,75 và +0,25.
    Nhóm vừa: mean 0,5, std = sqrt(4·0,25/3) ≈ 0,57735.
        GRPO: ±0,865875; Dr. GRPO: ±0,5.
    Tổng |A| của nhóm: GRPO 3·0,49990 + 1,49970 ≈ 2,9994 (dễ) so với 4·0,865875 ≈ 3,4635;
    Dr. GRPO 1,5 so với 2,0. Tỷ lệ dễ/vừa: GRPO ≈ 0,866, Dr. GRPO = 0,75, tức GRPO
    tăng trọng số tương đối của bài dễ (std nhỏ) lên 1/0,866 ≈ 1,155 lần.

Ví dụ 3 · gộp loss, per_token [[-1], [1, 1, 1]], mask toàn 1, L_max = 4.
    GRPO:     (−1/1 + 3/3) / 2 = 0,0
    DAPO:     (−1 + 3) / 4 = 0,5
    Dr. GRPO: (−1 + 3) / (2·4) = 0,25

Ví dụ 4 · thiên lệch độ dài với completion sai (advantage âm, token loss = +1 mỗi token).
    Completion sai ngắn 2 token và sai dài 8 token, batch G = 2, L_max = 8.
    Trọng số mỗi token: GRPO 1/(2·2) = 0,25 (ngắn) và 1/(2·8) = 0,0625 (dài), tức token
    của câu sai dài bị phạt nhẹ hơn 4 lần. Dr. GRPO: 1/(2·8) = 0,0625 cho cả hai.
"""

import math

import pytest

from dr_grpo import dr_grpo_advantages, dr_grpo_aggregate
from rlvr.objectives import aggregate_loss, group_advantages


def approx(x):
    return pytest.approx(x, abs=1e-6)


def test_example1_advantages():
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo == [approx(0.865875), approx(-0.865875), approx(-0.865875), approx(0.865875)]
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]


def test_example2_difficulty_bias():
    easy, mid = [1, 1, 1, 0], [1, 1, 0, 0]
    g_easy, _ = group_advantages(easy, 4)
    g_mid, _ = group_advantages(mid, 4)
    assert g_easy[3] == approx(-0.75 / 0.5001)
    assert g_easy[0] == approx(0.25 / 0.5001)
    assert dr_grpo_advantages(easy, 4) == [0.25, 0.25, 0.25, -0.75]
    assert dr_grpo_advantages(mid, 4) == [0.5, 0.5, -0.5, -0.5]

    ratio_grpo = sum(map(abs, g_easy)) / sum(map(abs, g_mid))
    ratio_dr = sum(map(abs, dr_grpo_advantages(easy, 4))) / sum(map(abs, dr_grpo_advantages(mid, 4)))
    assert ratio_dr == approx(0.75)
    assert ratio_grpo == pytest.approx(0.866, abs=1e-3)
    assert ratio_grpo > ratio_dr


def test_example3_aggregation():
    per_token, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == approx(0.5)
    assert dr_grpo_aggregate(per_token, mask, max_len=4) == approx(0.25)


def test_example4_length_bias():
    short, long_ = [1.0] * 2, [1.0] * 8
    # Trọng số của một token = đạo hàm của loss gộp theo token loss đó.
    def weight(fn, row):
        per_token = [list(short), list(long_)]
        mask = [[1] * 2, [1] * 8]
        base = fn(per_token, mask)
        per_token[row][0] += 1.0
        return fn(per_token, mask) - base

    grpo = lambda p, m: aggregate_loss(p, m, "grpo")
    dr = lambda p, m: dr_grpo_aggregate(p, m, max_len=8)
    assert weight(grpo, 0) == approx(0.25)
    assert weight(grpo, 1) == approx(0.0625)
    assert weight(dr, 0) == approx(0.0625)
    assert weight(dr, 1) == approx(0.0625)


def test_mask_and_constant_denominator():
    # Token mask=0 không tính, mẫu số vẫn là G * L_max.
    assert dr_grpo_aggregate([[2.0, 100.0], [1.0]], [[1, 0], [1]], max_len=2) == approx(0.75)
    assert dr_grpo_aggregate([], [], max_len=4) == 0.0


def test_zero_std_group_still_zero():
    assert dr_grpo_advantages([1.1] * 8, 8) == [0.0] * 8


@pytest.mark.parametrize("bad", [0, -1, True, 2.0])
def test_rejects_bad_max_len(bad):
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0]], [[1]], max_len=bad)


def test_rejects_row_longer_than_max_len():
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0, 1.0, 1.0]], [[1, 1, 1]], max_len=2)


def test_rejects_non_finite():
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[math.nan]], [[1]], max_len=2)
