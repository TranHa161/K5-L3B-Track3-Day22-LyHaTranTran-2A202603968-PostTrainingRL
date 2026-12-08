"""Test cho bonus S3. Chạy: python -m pytest submission/stretch -q"""

import pytest

from json_verifier import verify_json

ACCEPT = [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity":12}\n', "12"),
    ('{\n  "net_quantity": -206\n}', "-206"),
    ('{"net_quantity": 0}', "0"),
    ('{"net_quantity": 13784}', "13784"),
]

# Khóa trùng: json.loads mặc định lấy giá trị cuối, nên ca đầu sẽ lọt nếu không chặn.
DUPLICATE_KEYS = [
    ('{"net_quantity": 5, "net_quantity": 12}', "12"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12"),
    ('{"net_quantity": 12, "x": {"a": 1, "a": 2}}', "12"),
]

# bool là lớp con của int trong Python: True == 1, False == 0.
BOOL_VALUES = [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
]

WRONG_VALUES = [
    ('{"net_quantity": 13}', "12"),            # sai số
    ('{"net_quantity": "12"}', "12"),          # chuỗi thay vì số
    ('{"net_quantity": 12.0}', "12"),          # số thực
    ('{"net_quantity": 1.2e1}', "12"),         # số mũ
    ('{"net_quantity": null}', "0"),
    ('{"net_quantity": [12]}', "12"),
    ('{"net_quantity": NaN}', "0"),
    ('{"net_quantity": Infinity}', "0"),
    ('{"net_quantity": -0}', "1"),             # parse ra 0, khác đáp án
]

MALFORMED = [
    ('{"net_quantity": 12', "12"),                              # thiếu }
    ('Đáp số: 12', "12"),                                       # không phải JSON
    ('12', "12"),                                               # JSON nhưng không phải object
    ('[{"net_quantity": 12}]', "12"),
    ('```json\n{"net_quantity": 12}\n```', "12"),               # code fence
    ('{"net_quantity": 12} {"net_quantity": 12}', "12"),        # hai object
    ('Tôi tính được 12.\n{"net_quantity": 12}', "12"),          # text trước
    ('{"net_quantity": 12}\nĐáp số: 12', "12"),                 # text sau
    ('{"net_quantity": 12, "unit": "kg"}', "12"),               # khóa thừa
    ('{"quantity": 12}', "12"),                                 # sai tên khóa
    ('{"Net_Quantity": 12}', "12"),
    ('', "12"),
]


@pytest.mark.parametrize("text,answer", ACCEPT)
def test_accepts_valid_json(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", DUPLICATE_KEYS)
def test_rejects_duplicate_keys(text, answer):
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text,answer", BOOL_VALUES)
def test_rejects_bool(text, answer):
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text,answer", WRONG_VALUES)
def test_rejects_wrong_value(text, answer):
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text,answer", MALFORMED)
def test_rejects_malformed(text, answer):
    assert verify_json(text, answer) == 0.0


def test_truncated_is_zero():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0


@pytest.mark.parametrize("answer", ["012", "+12", "12.0", "", " 12"])
def test_rejects_non_canonical_answer(answer):
    with pytest.raises(ValueError):
        verify_json('{"net_quantity": 12}', answer)


def test_rejects_non_bool_truncated():
    with pytest.raises(ValueError):
        verify_json('{"net_quantity": 12}', "12", truncated=1)
