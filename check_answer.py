from collections import defaultdict
from pathlib import Path
import sys
import pandas as pd
import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent
ANSWER_PATH = BASE_DIR / "answer.csv"
REQUESTS_PATH = BASE_DIR / "requests.parquet"
HISTORY_PATH = BASE_DIR / "history.parquet"
CATALOG_PATH = BASE_DIR / "catalog.parquet"


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    if not ANSWER_PATH.exists():
        print(f"FAIL: {ANSWER_PATH} not found")
        return 1

    req = pd.read_parquet(REQUESTS_PATH, columns=["request_id", "user_id", "anchor_item_id"])
    req_ids = [str(x) for x in req["request_id"].tolist()]
    req_set = set(req_ids)
    anchor_by_req = {
        str(r): str(a)
        for r, a in zip(req["request_id"].tolist(), req["anchor_item_id"].tolist())
    }
    user_by_req = {
        str(r): str(u)
        for r, u in zip(req["request_id"].tolist(), req["user_id"].tolist())
    }
    target_users = set(user_by_req.values())

    try:
        sub = pd.read_csv(ANSWER_PATH, dtype=str, keep_default_na=False)
    except Exception as exc:
        print(f"FAIL: cannot read answer.csv: {exc}")
        return 1

    expected_cols = ["request_id", "item_ids"]
    if list(sub.columns) != expected_cols:
        errors.append(f"columns={list(sub.columns)}, expected={expected_cols}")

    if len(sub) != len(req):
        errors.append(f"row count={len(sub)}, expected={len(req)}")

    sub_ids = sub["request_id"].tolist() if "request_id" in sub.columns else []
    if len(set(sub_ids)) != len(sub_ids):
        errors.append("duplicate request_id in answer.csv")

    missing_reqs = req_set - set(sub_ids)
    extra_reqs = set(sub_ids) - req_set
    if missing_reqs:
        errors.append(f"missing {len(missing_reqs)} request_id(s), e.g. {next(iter(missing_reqs))}")
    if extra_reqs:
        errors.append(f"extra {len(extra_reqs)} request_id(s), e.g. {next(iter(extra_reqs))}")

    # Собираем все first_text_message по целевым пользователям
    contacted_by_user: dict[str, set[str]] = defaultdict(set)
    if HISTORY_PATH.exists():
        pf = pq.ParquetFile(HISTORY_PATH)
        for rg in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["user_id", "item_id", "event_type"])
            for u, i, e in zip(
                tbl["user_id"].to_pylist(),
                tbl["item_id"].to_pylist(),
                tbl["event_type"].to_pylist(),
            ):
                if e == "first_text_message" and u is not None and i is not None:
                    us = str(u)
                    if us in target_users:
                        contacted_by_user[us].add(str(i))

    # Опциональная проверка каталога (активность и microcat/region)
    active_items: set[str] | None = None
    mr_by_item: dict[str, tuple[str, str]] = {}
    if CATALOG_PATH.exists():
        cat_schema = set(pq.read_schema(CATALOG_PATH).names)
        cols = [c for c in ["item_id", "microcat_id", "region_id", "is_active", "active"] if c in cat_schema]
        cat = pd.read_parquet(CATALOG_PATH, columns=cols).drop_duplicates("item_id")
        active_col = "is_active" if "is_active" in cat.columns else ("active" if "active" in cat.columns else None)
        if active_col:
            active_items = {
                str(i) for i, a in zip(cat["item_id"].tolist(), cat[active_col].tolist()) if bool(a)
            }
        if "microcat_id" in cat.columns and "region_id" in cat.columns:
            mr_by_item = {
                str(i): (str(m), str(r))
                for i, m, r in zip(cat["item_id"].tolist(), cat["microcat_id"].tolist(), cat["region_id"].tolist())
            }

    anchor_or_contacted_hits = 0
    inactive_hits = 0
    mr_mismatch_hits = 0

    if "request_id" in sub.columns and "item_ids" in sub.columns:
        for rid, raw_items in zip(sub["request_id"].tolist(), sub["item_ids"].tolist()):
            rid_s = str(rid)
            tokens = [t for t in str(raw_items).strip().split(" ") if t != ""]

            if len(tokens) != 10:
                errors.append(f"{rid_s}: expected 10 item_ids, got {len(tokens)}")
                continue
            if len(set(tokens)) != 10:
                errors.append(f"{rid_s}: duplicate item_ids inside row")

            anchor_s = anchor_by_req.get(rid_s)
            uid_s = user_by_req.get(rid_s)
            banned = set(contacted_by_user.get(uid_s, ()))
            if anchor_s is not None:
                banned.add(anchor_s)

            if set(tokens) & banned:
                anchor_or_contacted_hits += 1
                if len(errors) < 20:
                    errors.append(f"{rid_s}: anchor or previously contacted item in recommendations")

            if active_items is not None:
                bad_act = [t for t in tokens if t not in active_items]
                if bad_act:
                    inactive_hits += 1

            if anchor_s in mr_by_item:
                anchor_mr = mr_by_item[anchor_s]
                bad_mr = [t for t in tokens if t in mr_by_item and mr_by_item[t] != anchor_mr]
                if bad_mr:
                    mr_mismatch_hits += 1

    if inactive_hits:
        warnings.append(f"{inactive_hits} row(s) contain inactive/missing catalog items")
    if mr_mismatch_hits:
        warnings.append(f"{mr_mismatch_hits} row(s) contain items from another (microcat_id, region_id)")

    for w in warnings:
        print(f"WARN: {w}")

    if errors:
        print(f"FAIL: {len(errors)} error(s) found (banned hits={anchor_or_contacted_hits})")
        for err in errors[:10]:
            print("  -", err)
        return 1

    print(f"OK: answer.csv passed all format checks. (rows={len(sub)}, banned_hits={anchor_or_contacted_hits})")
    return 0


if __name__ == "__main__":
    sys.exit(main())