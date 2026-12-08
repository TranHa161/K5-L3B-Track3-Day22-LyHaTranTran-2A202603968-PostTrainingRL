"""Bonus S4: biến thể objective Dr. GRPO ("GRPO Done Right", Liu et al., 2025).

Dr. GRPO bỏ hai hệ số chuẩn hóa của GRPO mà bài báo cho là gây thiên lệch:

1. Thiên lệch độ khó (question-level difficulty bias). GRPO chia advantage cho std
   của nhóm. Bài quá dễ hoặc quá khó có std nhỏ nên advantage bị phóng to, và các
   bài này nhận trọng số lớn hơn. Dr. GRPO chỉ trừ trung bình nhóm: A_i = r_i - mean(r).
   Đây chính là group_advantages(..., scale="none") của rlvr/objectives.py.

2. Thiên lệch độ dài (response-level length bias). GRPO chia loss của completion i
   cho |o_i|, nên mỗi token của completion ngắn có trọng số lớn hơn. Với advantage
   âm, completion sai mà dài bị phạt nhẹ hơn trên từng token, đẩy model viết dài
   khi sai. Dr. GRPO chia tổng loss cho một HẰNG SỐ G * L_max (L_max là
   max_completion_length, lab này dùng 128), không phụ thuộc độ dài thật.

So sánh trọng số của một token thuộc completion i trong batch G completion:
    GRPO:     1 / (G * |o_i|)
    DAPO:     1 / sum_j |o_j|
    Dr. GRPO: 1 / (G * L_max)

Hàm ở đây tái dùng clipped_token_loss và group_advantages của rlvr/objectives.py
(không sửa tệp đó). Chỉ dùng thư viện chuẩn.
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage của Dr. GRPO: r_i - mean nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss token có mask=1 chia cho hằng số len(per_token) * max_len.

    Cùng ràng buộc đầu vào như aggregate_loss; max_len là int dương và không nhỏ
    hơn độ dài hàng dài nhất. Batch rỗng trả 0.0.
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")
    total = 0.0
    for losses, m_row in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(m_row, list) or len(losses) != len(m_row):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        if len(losses) > max_len:
            raise ValueError("Hàng dài hơn max_len.")
        for v, m in zip(losses, m_row):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("Token loss phải là số hữu hạn.")
            if isinstance(m, bool) or m not in (0, 1):
                raise ValueError("mask chỉ được chứa int 0 hoặc 1.")
            if m == 1:
                total += float(v)
    if not per_token:
        return 0.0
    return total / (len(per_token) * max_len)
