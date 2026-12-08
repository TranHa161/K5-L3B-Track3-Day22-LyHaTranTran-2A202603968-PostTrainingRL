"""Pass-at-k and paired, family-stratified intervals."""
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("ba dict phải có cùng tập ID khác rỗng")
    if not all(_nonempty_str(key) for key in a):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_real(a[key]) and _is_real(b[key]) for key in a):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not all(_nonempty_str(families[key]) for key in a):
        raise ValueError("tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương")
    if not _is_int(seed):
        raise ValueError("seed phải là int")

    delta = {key: a[key] - b[key] for key in a}
    groups: dict[str, list[str]] = {}
    for key in sorted(delta):
        groups.setdefault(families[key], []).append(key)
    ordered = [[delta[key] for key in groups[family]] for family in sorted(groups)]
    total = sum(len(values) for values in ordered)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for values in ordered:
            m = len(values)
            for _ in range(m):
                acc += values[rng.randrange(m)]
        means.append(acc / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    point = sum(delta.values()) / len(delta)
    return (point, lo, hi)


_ROW_STR = ("checkpoint", "family", "id")
_ROW_BOOL = ("greedy", "formatted", "truncated")


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("mỗi dòng phải là dict")
    for key in _ROW_STR:
        if not _nonempty_str(row.get(key)):
            raise ValueError(f"{key} phải là str khác rỗng")
    for key in _ROW_BOOL:
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm")


def _mean(values) -> float:
    return sum(values) / len(values)


def _aggregate(rows: list[dict], k_list) -> dict:
    by_id: dict[str, list[dict]] = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    out = {}
    for k in k_list:
        scores = []
        for key in sorted(by_id):
            sampled = [row for row in by_id[key] if not row["greedy"]]
            scores.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
        out[f"pass_at_{k}"] = _mean(scores)
    greedy = [row for row in rows if row["greedy"]]
    out["greedy_accuracy"] = _mean([row["correct"] for row in greedy])
    out["format_rate"] = _mean([1 if row["formatted"] else 0 for row in rows])
    out["truncation_rate"] = _mean([1 if row["truncated"] else 0 for row in rows])
    out["mean_length"] = _mean([row["length"] for row in rows])
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    try:
        k_list = tuple(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là dãy int") from exc
    if not k_list or not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        _check_row(row)
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for group in pairs.values():
        if len({row["family"] for row in group}) != 1:
            raise ValueError("mỗi cặp checkpoint và id chỉ có một họ")
        idx = [row["sample_idx"] for row in group]
        if len(set(idx)) != len(idx):
            raise ValueError("trùng sample_idx trong cặp")
        n_greedy = sum(1 for row in group if row["greedy"])
        n_sampled = len(group) - n_greedy
        if n_greedy != 1 or n_sampled < 1:
            raise ValueError("mỗi cặp cần đúng một greedy và ít nhất một mẫu thường")
        if max(k_list) > n_sampled:
            raise ValueError("k vượt quá số mẫu thường")

    by_ckpt: dict[str, list[dict]] = {}
    for row in rows:
        by_ckpt.setdefault(row["checkpoint"], []).append(row)
    result = {}
    for checkpoint in sorted(by_ckpt):
        ckpt_rows = by_ckpt[checkpoint]
        summary = _aggregate(ckpt_rows, k_list)
        fams: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            fams.setdefault(row["family"], []).append(row)
        summary["by_family"] = {family: _aggregate(fams[family], k_list) for family in sorted(fams)}
        result[checkpoint] = summary
    return result
