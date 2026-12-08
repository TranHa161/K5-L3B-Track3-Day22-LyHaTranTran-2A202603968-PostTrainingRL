"""Bonus S3: verifier cho đầu ra JSON có trường `net_quantity`.

Hợp đồng (chặt, giống tinh thần C1):
- Completion bị cắt ngang (truncated=True) luôn được 0.
- Bỏ whitespace hai đầu; phần còn lại phải là đúng MỘT JSON object, không có text
  thừa trước/sau (không chấp nhận code fence, lời giải kèm theo, hai object nối nhau).
- Object có đúng một khóa `net_quantity`. Khóa trùng (duplicate keys) bị loại, kể cả
  khi hai giá trị giống nhau, vì `json.loads` mặc định giữ giá trị cuối và có thể bị
  lợi dụng: {"net_quantity": 5, "net_quantity": 12}.
- Giá trị phải là số nguyên JSON thật: không nhận bool (`true` là int trong Python),
  float (`12.0`, `1e1`), chuỗi (`"12"`), null, list, NaN/Infinity.
- Giá trị phải bằng đáp án (answer là str nguyên chuẩn C0, ví dụ "12", "-206").

Chỉ dùng thư viện chuẩn.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)
FIELD = "net_quantity"


class _Reject(ValueError):
    """Đầu ra vi phạm hợp đồng JSON."""


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate keys")
    return dict(pairs)


def _reject_constant(name: str) -> object:
    raise _Reject(f"hằng số không hợp lệ: {name}")


def _reject_float(text: str) -> object:
    raise _Reject(f"số thực không hợp lệ: {text}")


def parse_net_quantity(text: str) -> int:
    """Trả giá trị `net_quantity` nếu text đúng hợp đồng, ngược lại raise ValueError."""
    if not isinstance(text, str):
        raise _Reject("text phải là str")
    body = text.strip()
    if not body.startswith("{"):
        raise _Reject("phải là JSON object")
    try:
        # json.loads báo lỗi "Extra data" nếu còn ký tự sau object đầu tiên.
        obj = json.loads(
            body,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except json.JSONDecodeError as error:
        raise _Reject(f"JSON lỗi: {error}") from None
    if not isinstance(obj, dict) or set(obj) != {FIELD}:
        raise _Reject(f"object phải có đúng một khóa {FIELD!r}")
    value = obj[FIELD]
    if isinstance(value, bool) or not isinstance(value, int):
        raise _Reject(f"{FIELD} phải là số nguyên, không phải {type(value).__name__}")
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 nếu đầu ra JSON đúng hợp đồng và đúng đáp án, ngược lại 0.0."""
    if not isinstance(truncated, bool):
        raise ValueError("truncated phải là bool")
    if not isinstance(answer, str) or not _CANONICAL_INT.fullmatch(answer):
        raise ValueError("answer phải là số nguyên chuẩn dạng str")
    if truncated:
        return 0.0
    try:
        value = parse_net_quantity(text)
    except _Reject:
        return 0.0
    return float(value == int(answer))
