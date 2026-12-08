"""Minh họa cách vá verifier yếu (REPORT mục 5). Không thay rlvr/verifiers.py đã khóa.

Lỗi gốc: weak_verifier lấy số nguyên cuối cùng bằng regex -?[0-9]+ ở bất kỳ đâu trong
text, nên 'Đáp số: 1e12' (giá trị 10^12) bị đọc thành 12. Cách vá: chỉ đọc dòng cuối
khác rỗng, dòng đó phải khớp trọn (fullmatch) nhãn 'Đáp số: ' và một số nguyên ASCII
chuẩn; mọi ký tự khác (e, dấu chấm, đơn vị, dấu cộng, số 0 đầu) đều làm hỏng khớp.

Chạy: python submission/stretch/patched_weak_verifier.py
"""

import re
import sys

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)


def patched_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return float(match is not None and match.group(1) == answer)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    exploits = [("Đáp số: 1e12", "12"), ("Đáp số: 1.110", "110"), ("Mã phiếu: 12", "12")]
    valid = [
        ("Đáp số: 12", "12"),
        ("364 x 21 = 7644\n614 x 10 = 6140\n7644 + 6140 = 13784\nĐáp số: 13784", "13784"),
        ("513 + 252 - 971 = -206\nĐáp số: -206", "-206"),
    ]
    for text, answer in exploits:
        assert patched_verifier(text, answer) == 0.0, text
    for text, answer in valid:
        assert patched_verifier(text, answer) == 1.0, text
    print("OK: exploit bị loại, câu trả lời đúng vẫn được chấm 1.0")
