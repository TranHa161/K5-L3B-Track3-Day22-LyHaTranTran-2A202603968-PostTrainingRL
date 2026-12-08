"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _require(row, fields: dict) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for name, kind in fields.items():
        if name not in row:
            raise ValueError(f"Thiếu trường {name}.")
        value = row[name]
        if kind is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = isinstance(value, kind)
        if not ok:
            raise ValueError(f"Trường {name} sai kiểu.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    fields = {"label": bool, "truncated": bool, "text": str, "answer": str}
    for row in rows:
        _require(row, fields)
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict = sum(1 for row in negatives
                 if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    fields = {"checkpoint": str, "family": str, "id": str, "text": str, "answer": str,
              "sample_idx": int, "greedy": bool, "truncated": bool}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        _require(row, {"checkpoint": str, "greedy": bool})
    selected = [row for row in rows if row["checkpoint"] == "dapo" and not row["greedy"]]
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    deltas: dict[str, list[float]] = {}
    for row in selected:
        _require(row, fields)
        key = (row["id"], row["sample_idx"])
        if key in seen:
            raise ValueError("Cặp ID và sample_idx bị lặp.")
        seen.add(key)
        if family_of.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("Một ID thuộc nhiều họ.")
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas.setdefault(row["id"], []).append(delta)
    by_family: dict[str, list[float]] = {}
    for task_id in sorted(deltas):
        values = deltas[task_id]
        by_family.setdefault(family_of[task_id], []).append(sum(values) / len(values))
    return {family: sum(values) / len(values) for family, values in sorted(by_family.items())}
