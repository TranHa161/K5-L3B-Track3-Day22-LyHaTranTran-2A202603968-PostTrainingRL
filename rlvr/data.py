"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math
from collections import defaultdict

from rlvr.prompting import prompt_hash

_ALLOWED_EXPR_CHARS = frozenset("0123456789+-*() \t\n\r\v\f")
_SPLIT_RANK = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_passrate_rows(passrates: list[dict]) -> dict[str, int]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là danh sách.")
    by_id: dict[str, int] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        qid = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(qid, str) or not qid:
            raise ValueError("id phải là chuỗi khác rỗng.")
        if qid in by_id:
            raise ValueError(f"Trùng id trong passrates: {qid}")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là chuỗi khác rỗng.")
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError("c phải là số nguyên trong [0, 8].")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError("n nếu có phải bằng 8.")
        by_id[qid] = c
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    if not expr.strip() or any(ch not in _ALLOWED_EXPR_CHARS for ch in expr):
        raise ValueError(f"Biểu thức không hợp lệ: {expr!r}")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Biểu thức sai cú pháp: {expr!r}") from exc

    def canonical(node: ast.AST) -> str:
        if isinstance(node, ast.Expression):
            return canonical(node.body)
        if isinstance(node, ast.Constant) and _is_strict_int(node.value):
            return str(node.value)
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and _is_strict_int(node.operand.value)
        ):
            return str(-node.operand.value)
        if isinstance(node, ast.BinOp):
            left = canonical(node.left)
            right = canonical(node.right)
            if isinstance(node.op, ast.Add):
                op = "+"
                if left > right:
                    left, right = right, left
            elif isinstance(node.op, ast.Mult):
                op = "*"
                if left > right:
                    left, right = right, left
            elif isinstance(node.op, ast.Sub):
                op = "-"
            else:
                raise ValueError("Toán tử nhị phân không được hỗ trợ.")
            return f"({left}{op}{right})"
        raise ValueError("Nút AST không hợp lệ.")

    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    heldout_set = set(heldout_families)

    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        qid = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not isinstance(qid, str) or not qid:
            raise ValueError("id phải là chuỗi khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là chuỗi khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là danh sách message hợp lệ.")
        if split not in _SPLIT_RANK:
            raise ValueError(f"split không hợp lệ: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split not in ("train_pool", "dev"):
                raise ValueError(f"Họ ngoài heldout_families không thể có split {split!r}.")
            target_split = split

        fp = expr_fingerprint(expr)
        p_hash = prompt_hash(prompt)
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        sort_key = (qid, _SPLIT_RANK[target_split], canonical_json)
        prepared.append((sort_key, row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, p_hash, fp in prepared:
        qid = row["id"]
        if qid in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(qid)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    p_f = float(p)
    return float(p_f ** G + (1.0 - p_f) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là số nguyên >= 0.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    _validate_passrate_rows(passrates)
    if n == 0:
        return []

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = defaultdict(list)
    for row in eligible:
        by_family[row["family"]].append(row["id"])

    families = sorted(by_family)
    indices = {fam: 0 for fam in families}
    selected: list[str] = []
    while len(selected) < n:
        for fam in families:
            idx = indices[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                indices[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    by_id = _validate_passrate_rows(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là danh sách.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids chứa phần tử trùng lặp.")

    if not ids:
        return 0.0

    total = 0.0
    for qid in ids:
        if not isinstance(qid, str) or qid not in by_id:
            raise ValueError(f"ID không hợp lệ hoặc không tồn tại: {qid!r}")
        total += zero_std_prob(by_id[qid] / 8.0, G)
    return total / len(ids)
