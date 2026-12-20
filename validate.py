"""Сравнение каскадов на сохранённой выборке. Запускать рядом с predict.py."""
import csv
import math
import tempfile
from itertools import zip_longest
from pathlib import Path

import predict as p
import polars as pl

ROOT = Path(__file__).resolve().parent
CUTOFF = -p.DAY
U, A, I, T, Q, G, KEY = p.U, p.A, p.I, p.T, p.Q, p.G, p.KEY
DISCOUNTS = [1 / math.log2(pos + 1) for pos in range(1, 11)]


def compare_files(base, filled):
    """Проверяем именно сохранённые результаты, не записывая в CSV."""
    count = extended = 0
    with base.open(encoding="utf-8-sig", newline="") as a, filled.open(encoding="utf-8-sig", newline="") as b:
        first, second = csv.reader(a), csv.reader(b)
        for reader in (first, second):
            p.check(next(reader, None) == [Q, "item_ids"], "Ошибка заголовка CSV")
        for old, new in zip_longest(first, second):
            p.check(old and new and len(old) == len(new) == 2 and old[0] == new[0],
                    f"Различаются запросы в {base.name}, строка {count+2}")
            before, after = old[1].split(), new[1].split()
            p.check(after[:len(before)] == before, f"Изменились старые позиции для {old[0]}")
            p.check(len(after) == len(set(after)) <= 10, f"Ошибка списка для {old[0]}")
            count += 1
            extended += len(after) > len(before)
    print(f"{base.name} | сохранён порядок для {count:,} запросов | дополнено {extended:,}")


def prepare(history, queries, folder):
    # Переносим ноль времени на сутки назад, чтобы формула давности осталась прежней.
    past = history.filter(pl.col(T) < CUTOFF).with_columns(pl.col(T) - CUTOFF)
    groups = queries.select(*G, "block").drop_nulls().unique().lazy()
    week = (
        past.filter((pl.col(T) >= -7 * p.DAY) & pl.col("event_type").is_in(["view", "favorite"]))
        .select(U, I, *G, T, (pl.col("event_type") == "favorite").alias("fav"))
        .drop_nulls().join(groups, on=G, how="inner")
    )
    p.split_table(week, folder)
    # Старые контакты исключаются за весь доступный период до границы.
    return (past.filter(pl.col("event_type") == "first_text_message")
            .select(U, I).join(queries.lazy().select(U).unique(), on=U, how="semi")
            .unique().collect(engine="streaming"))


def extend(first, more, anchor, blocked):
    ids = list(first)
    seen = set(ids)
    for item in more or ():
        if len(ids) >= 100:
            break
        if item != anchor and item not in seen and item not in blocked:
            ids.append(item)
            seen.add(item)
    return ids


def candidates(q, week, contacts):
    denied = contacts.join(q.select(U).unique(), on=U, how="semi")
    blocked = {u: set(ids) for u, ids in denied.group_by(U).agg(I).iter_rows()}
    items = week.group_by(*KEY, I).agg(
        pl.col(T).max(), (~pl.col("fav")).sum().alias("views"), pl.col("fav").any()
    )
    # Исторического снимка каталога нет. Берём известные в тот момент объявления.
    known = items.select(I, *G).unique()
    near = p.similar(items, q.select(A, *G).unique(), known)
    own = items.join(q.select(KEY).unique(), on=KEY, how="semi")
    short = p.personal(own, denied)
    score = (1 + pl.col("views").cast(pl.Float64).log1p() + 3 * pl.col("fav").cast(pl.Int32)) / (1 - pl.col(T) / p.DAY)
    # Одна лишняя позиция для возможного исключения самой опоры.
    long = (own.join(denied, on=[U, I], how="anti").with_columns(score.alias("score"))
            .sort(["score", I], descending=[True, False])
            .group_by(KEY).agg(pl.col(I).head(101).alias("long")))
    popular = (items.group_by(*G, I).len().sort(["len", I], descending=[True, False])
               .group_by(G).agg(pl.col(I).head(100)))
    reserve = {(m, r): ids for m, r, ids in popular.iter_rows()}
    lists = (q.join(short, on=KEY, how="left").join(long, on=KEY, how="left")
             .join(near, on=[A, *G], how="left"))
    for req, u, a, m, r, prev, full, neighbors in lists.select(
        Q, U, A, *G, "personal", "long", "similar"
    ).iter_rows():
        ban = blocked.get(u, ())
        extra = reserve.get((m, r), ())
        plain = extend(extend([], full, a, ban), neighbors, a, ban)
        filled = extend(plain, extra, a, ban)
        p.check(plain[:10] == p.cascade(a, prev, neighbors, ban), "Ошибка каскада")
        p.check(filled[:10] == p.cascade(a, prev, neighbors, ban, extra), "Ошибка дополнения")
        yield req, plain, filled


def metric(ids, truth):
    dcg = sum(w for item, w in zip(ids, DISCOUNTS) if item in truth)
    ideal = sum(DISCOUNTS[:len(truth)])
    return dcg / ideal, len(truth.intersection(ids[:100])) / len(truth)


def main(root=ROOT):
    artifacts = root / "artifacts"
    qfile, lfile = artifacts / "val_requests.parquet", artifacts / "val_labels.parquet"
    for path in (qfile, lfile, root / "data" / "history.parquet"):
        p.check(path.is_file(), f"Не найден файл {path}")
    for name in ("answer.csv", "answer_extra.csv"):
        before, after = root / "baseline" / name, root / "filled" / name
        if before.is_file() and after.is_file():
            compare_files(before, after)
        else:
            print(f"{name} | сравнение CSV пропущено, нет двух версий файла")

    q = pl.read_parquet(qfile).rename({"anchor_microcat_id": G[0], "anchor_region_id": G[1]})
    p.check(q[Q].n_unique() == q.height and q[Q].null_count() == 0, "Проверь request_id")
    p.check(q["anchor_view_offset_us"].is_between(CUTOFF - p.DAY // 4, CUTOFF, closed="left").fill_null(False).all(),
            "У запросов другое окно валидации")
    q = q.with_columns((pl.struct(G).hash(seed=42) % p.BLOCKS).alias("block"))
    labels = pl.read_parquet(lfile).select(Q, I).unique()
    p.check(labels.height and labels.join(q, on=Q, how="anti").is_empty(), "Проверь пары в val_labels")
    truth = {req: set(ids) for req, ids in labels.group_by(Q).agg(I).iter_rows()}
    print(f"Запросов {q.height:,} | с ответами {len(truth):,} | пар {labels.height:,}", flush=True)

    scores = [[], []]
    empty = [0, 0]
    complete = [0, 0]
    counts = improved = 0
    schema = {U: q.schema[U], I: q.schema[A], **{g:q.schema[g] for g in G}, T:pl.Int64, "fav":pl.Boolean}
    with tempfile.TemporaryDirectory(dir=artifacts, prefix="val_tmp_") as folder:
        contacts = prepare(pl.scan_parquet(root / "data" / "history.parquet"), q, Path(folder))
        blocks = sorted(q["block"].unique())
        for index, block in enumerate(blocks, 1):
            week = p.read_block(Path(folder), block, schema)
            for req, plain, filled in candidates(q.filter(pl.col("block") == block), week, contacts):
                counts += 1
                for j, ids in enumerate((plain, filled)):
                    empty[j] += not ids
                    complete[j] += len(ids) >= 10
                    if req in truth:
                        scores[j].append(metric(ids, truth[req]))
                if req in truth:
                    improved += scores[1][-1][0] > scores[0][-1][0]
            print(f"Блок {index}/{len(blocks)}", flush=True)
    p.check(counts == q.height and len(scores[0]) == len(truth), "Потеряны запросы")
    header = ["Метод", "NDCG@10", "Recall@100", "Пустых", "С десятью"]
    rows = []
    for j, name in enumerate(("Cascade", "Cascade + Fallback")):
        ndcg, recall = [sum(col)/len(truth) for col in zip(*scores[j])]
        rows.append([name, f"{ndcg:.6f}", f"{recall:.6f}", str(empty[j]), str(complete[j])])
    table = ["| " + " | ".join(row) + " |" for row in [header, ["---"]*5, *rows]]
    note = [
        "## Проверка резервных рекомендаций", "",
        f"Из {counts} запросов у {len(truth)} есть релевантные объявления. "
        "Метрики усреднены по ним. Число пустых и полных списков посчитано по всем запросам.", "",
        *table, "", f"NDCG@10 вырос у {improved} запросов с известными ответами.",
        "Для Recall@100 каждый каскад продолжен до 100 уникальных кандидатов, если их достаточно. "
        "Первые десять позиций сверены с функцией cascade из predict.py.",
        "", "Срез сделан за сутки до общего отсечения. Доступность кандидатов приближённо определяется "
        "по просмотрам и добавлениям в избранное за семь дней до среза. "
        "Исторический каталог активных объявлений отсутствует. Это локальная оценка.", "",
        "Финальные файлы с резервными рекомендациями формируются командой "
        "`python predict.py --fill --output filled` из окружения проекта."
    ]
    text = "\n".join(note)
    (artifacts / "fallback_report.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
