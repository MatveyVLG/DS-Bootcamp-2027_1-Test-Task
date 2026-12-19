from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

catalog = pd.read_parquet(BASE_DIR / "catalog.parquet")
history = pd.read_parquet(BASE_DIR / "history.parquet")
requests = pd.read_parquet(BASE_DIR / "requests.parquet")

# 0. Если в каталоге есть флаг активности, оставляем только активные объявления
for active_col in ("is_active", "active"):
    if active_col in catalog.columns:
        catalog = catalog[catalog[active_col].astype(bool)]
        break

# 1. Метаданные айтемов из каталога
cat_dedup = catalog[["item_id", "microcat_id", "region_id"]].drop_duplicates("item_id")
micro_by_item = dict(zip(cat_dedup["item_id"], cat_dedup["microcat_id"]))
region_by_item = dict(zip(cat_dedup["item_id"], cat_dedup["region_id"]))

items_by_mr = defaultdict(list)
for row in cat_dedup.itertuples(index=False):
    items_by_mr[(row.microcat_id, row.region_id)].append(row.item_id)

# 2. Кому пользователь уже писал (запрещено рекомендовать)
messaged_by_user = defaultdict(set)
msg_hist = history[history["event_type"] == "first_text_message"]
for row in msg_hist[["user_id", "item_id"]].drop_duplicates().itertuples(index=False):
    messaged_by_user[row.user_id].add(row.item_id)

# 3. Популярность по (microcat_id, region_id) и i2i co-occurrence
pop_by_mr = defaultdict(Counter)
user_items = defaultdict(list)

hist_sorted = history.sort_values("event_time_offset_us")
for row in hist_sorted[["user_id", "item_id", "event_type"]].itertuples(index=False):
    if row.event_type == "first_text_message":
        w = 3
    elif row.event_type == "favorite":
        w = 2
    else:
        w = 1

    m = micro_by_item.get(row.item_id)
    r = region_by_item.get(row.item_id)
    if m is not None and r is not None:
        pop_by_mr[(m, r)][row.item_id] += w

    user_items[row.user_id].append((row.item_id, w))

cooc = defaultdict(Counter)
for seq in user_items.values():
    recent = seq[-30:]
    n = len(recent)
    for i in range(n):
        a, wa = recent[i]
        for j in range(i + 1, min(i + 6, n)):
            b, wb = recent[j]
            if a != b:
                cooc[a][b] += wa * wb
                cooc[b][a] += wa * wb

all_catalog_items = cat_dedup["item_id"].tolist()

# 4. Формируем выдачу для каждого запроса
out_rows = []
for req in requests.itertuples(index=False):
    req_id = req.request_id
    uid = req.user_id
    anchor = req.anchor_item_id

    m = micro_by_item.get(anchor)
    r = region_by_item.get(anchor)
    forbidden = set(messaged_by_user.get(uid, ()))
    forbidden.add(anchor)

    candidates = []
    seen = set()

    def add_items(iterable, check_mr: bool = True) -> bool:
        for cand in iterable:
            if pd.isna(cand) or cand in forbidden or cand in seen:
                continue
            if check_mr and m is not None and r is not None:
                if micro_by_item.get(cand) != m or region_by_item.get(cand) != r:
                    continue
            seen.add(cand)
            candidates.append(cand)
            if len(candidates) == 10:
                return True
        return False

    cooc_anchor = cooc.get(anchor)
    pop_mr = pop_by_mr.get((m, r))

    done = False
    if cooc_anchor:
        done = add_items((k for k, _ in cooc_anchor.most_common(300)), check_mr=True)
    if not done and pop_mr:
        done = add_items((k for k, _ in pop_mr.most_common(300)), check_mr=True)
    if not done:
        done = add_items(items_by_mr.get((m, r), ()), check_mr=True)
    if not done:
        add_items(all_catalog_items, check_mr=False)

    out_rows.append({
        "request_id": req_id,
        "item_ids": " ".join(str(x) for x in candidates[:10]),
    })

sub = pd.DataFrame(out_rows, columns=["request_id", "item_ids"])
out_path = BASE_DIR / "answer.csv"
sub.to_csv(out_path, index=False, encoding="utf-8")
print(f"Saved {out_path}: shape={sub.shape}")