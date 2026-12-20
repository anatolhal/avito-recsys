"""Финальные рекомендации. Запуск из папки проекта описан в README."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")

import argparse
import tempfile
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent
DAY = 86_400_000_000  # микросекунды
U, I, A, T, Q = "user_id", "item_id", "anchor_item_id", "event_time_offset_us", "request_id"
G = ["microcat_id", "region_id"]
KEY = [U, *G]
BLOCKS = 32
PAIR_BATCH = 25_000
NEIGHBORS = 150


def check(ok, message):
    if not ok:
        raise ValueError(message)


def get_queries(data, history):
    small = pl.read_parquet(data / "requests.parquet")
    extra = pl.read_parquet(data / "requests_extra.parquet")
    for df in [small, extra]:
        check(
            df[Q].null_count() == 0 and df[Q].n_unique() == df.height,
            "Пропущенные или повторные request_id",
        )
    check(
        small.join(extra, on=small.columns, how="anti").is_empty(),
        "Часть запросов Stepik отсутствует в requests_extra",
    )

    # Время просмотра нужно для точного поиска опорного события.
    keys = [U, A, "anchor_view_offset_us"]
    views = (
        history.filter(
            (pl.col("event_type") == "view") & (pl.col(T) >= extra["anchor_view_offset_us"].min())
        )
        .select(U, pl.col(I).alias(A), pl.col(T).alias(keys[-1]), *G)
        .drop_nulls()
        .unique()
        .collect(engine="streaming")
    )
    queries = extra.join(views, on=keys, how="left")
    check(
        queries.height == extra.height and not any(queries[c].null_count() for c in G),
        "Для части запросов не удалось однозначно определить категорию и регион",
    )
    return small, queries.with_row_index("row")


def split_table(source, path):
    # Все объявления одной категории и региона попадут в один блок.
    source.sink_parquet(
        pl.PartitionBy(path, key="block", include_key=False),
        mkdir=True,
        engine="streaming",
        row_group_size=65_536,
    )


def read_block(path, number, schema):
    files = sorted((path / f"block={number}").glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema=schema)
    return pl.read_parquet(files, hive_partitioning=False)


def prepare(data, tmp, history, queries):
    groups = queries.select(*G, "block").unique().lazy()
    catalog = pl.scan_parquet(data / "catalog.parquet").select(I, *G).drop_nulls()
    split_table(catalog.join(groups, on=G, how="inner"), tmp / "catalog")

    week = (
        history.filter((pl.col(T) >= -7 * DAY) & pl.col("event_type").is_in(["view", "favorite"]))
        .select(U, I, *G, T, (pl.col("event_type") == "favorite").alias("fav"))
        .drop_nulls()
    )
    split_table(week.join(groups, on=G, how="inner"), tmp / "week")

    # Запрет на повторное сообщение распространяется на всю историю.
    return (
        history.filter(pl.col("event_type") == "first_text_message")
        .select(U, I)
        .join(queries.lazy().select(U).unique(), on=U, how="semi")
        .unique()
        .collect(engine="streaming")
    )


def personal(items, contacts):
    allowed = items.join(contacts, on=[U, I], how="anti")
    age = -pl.col(T) / DAY
    score = (1 + pl.col("views").cast(pl.Float64).log1p() + 3 * pl.col("fav").cast(pl.Int32)) / (
        1 + age
    )
    # Достаточно 11 позиций, поскольку позже исключим только саму опору.
    return (
        allowed.with_columns(score.alias("score"))
        .sort(["score", I], descending=[True, False])
        .group_by(KEY)
        .agg(pl.col(I).head(11).alias("personal"))
    )


def similar(items, anchors, active):
    # Одна строка соответствует одному покупателю и объявлению в группе.
    links = items.select(*KEY, I).rename({I: A}).join(anchors, on=[A, *G], how="semi").sort(A)
    peers = (
        items.select(*KEY, I, T)
        .join(links.select(KEY).unique(), on=KEY, how="semi")
        .sort([T, I], descending=[True, False])
        .group_by(KEY)
        .agg(pl.col(I).head(30))
        .explode(I, empty_as_null=False)
        .join(active, on=[I, *G], how="semi")
    )
    # Держим всех покупателей одного опорного объявления в одной партии.
    counts = links.group_by(A, maintain_order=True).len()
    offset = size = 0
    parts = []
    for n in counts["len"]:
        if size and size + n > PAIR_BATCH:
            parts.append(count_pairs(links.slice(offset, size), peers))
            offset += size
            size = 0
        size += n
    if size:
        parts.append(count_pairs(links.slice(offset, size), peers))
    if parts:
        return pl.concat(parts)
    return anchors.head(0).with_columns(
        pl.lit(None, dtype=pl.List(items.schema[I])).alias("similar")
    )


def count_pairs(links, peers):
    return (
        links.join(peers, on=KEY, how="inner")
        .filter(pl.col(A) != pl.col(I))
        .group_by(A, *G, I)
        .len()
        .sort(["len", I], descending=[True, False])
        .group_by(A, *G)
        .agg(pl.col(I).head(NEIGHBORS).alias("similar"))
    )


def cascade(anchor, previous, neighbors, blocked, reserve=()):
    result = []
    for source in (previous, neighbors, reserve):
        for item in source or ():
            if item != anchor and item not in blocked and item not in result:
                result.append(item)
                if len(result) == 10:
                    return result
    return result


def recommend_block(q, week, active, contacts, fill):
    # Предыдущие контакты исключаются отдельно для каждого покупателя.
    denied = contacts.join(q.select(U).unique(), on=U, how="semi")
    blocked = {user: set(ids) for user, ids in denied.group_by(U).agg(I).iter_rows()}
    items = week.group_by(*KEY, I).agg(
        pl.col(T).max(), (~pl.col("fav")).sum().alias("views"), pl.col("fav").any()
    )
    valid = items.join(active, on=[I, *G], how="semi")
    personal_lists = personal(valid.join(q.select(KEY).unique(), on=KEY, how="semi"), denied)
    i2i = similar(items, q.select(A, *G).unique(), active)
    lists = q.join(personal_lists, on=KEY, how="left").join(i2i, on=[A, *G], how="left")
    reserves = {}
    if fill:
        # Необязательный третий источник лишь дополняет короткие списки.
        popular = (
            valid.group_by(*G, I)
            .len()
            .sort(["len", I], descending=[True, False])
            .group_by(G)
            .agg(pl.col(I).head(100))
        )
        reserves = {(m, r): ids for m, r, ids in popular.iter_rows()}

    rows = []
    for row, u, a, m, r, prev, near in lists.select(
        "row", U, A, *G, "personal", "similar"
    ).iter_rows():
        ids = cascade(a, prev, near, blocked.get(u, ()), reserves.get((m, r)))
        rows.append((row, ids))
    answers = pl.DataFrame(
        rows, schema={"row": q.schema["row"], "ids": pl.List(q.schema[A])}, orient="row"
    )
    # Отдельная проверка отобранных объявлений до записи CSV.
    pairs = (
        answers.join(q.select("row", U, A, *G), on="row")
        .explode("ids", empty_as_null=False)
        .rename({"ids": I})
    )
    check(pairs.filter(pl.col(A) == pl.col(I)).is_empty(), "В выдаче есть опора")
    check(pairs.join(denied, on=[U, I], how="semi").is_empty(), "В выдаче есть прошлый контакт")
    check(pairs.join(active, on=[I, *G], how="anti").is_empty(), "Ошибка проверки каталога")
    check(
        answers.filter(
            (pl.col("ids").list.len() > 10)
            | (pl.col("ids").list.n_unique() != pl.col("ids").list.len())
        ).is_empty(),
        "Больше 10 рекомендаций или повторные объявления",
    )
    return answers.select(
        "row",
        pl.col("ids").list.len().alias("n"),
        pl.col("ids").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids"),
    )


def write_output(small, queries, pieces, tmp, output):
    result = (
        queries.select("row", Q)
        .join(pl.concat(pieces), on="row", how="left", validate="1:1")
        .sort("row")
    )
    check(result["n"].null_count() == 0, "Потеряны запросы")
    stepik = small.select(Q).join(result, on=Q, how="left", maintain_order="left", validate="1:1")
    names = ["answer.csv", "answer_extra.csv"]
    for name, frame in zip(names, [stepik, result]):
        path = tmp / name
        df = frame.select(Q, "item_ids")
        check(df["item_ids"].null_count() == 0, "Нет ответа на один из запросов")
        check(not df[Q].str.contains(r'[,\r\n"]').any(), "Спецсимвол в request_id")
        df.write_csv(path, quote_style="never", line_terminator="\n")
        loaded = pl.read_csv(
            path, schema_overrides={Q: pl.String, "item_ids": pl.String}, empty_string_is_null=False
        )
        check(df.equals(loaded), f"Ошибка повторного чтения {name}")
        if name == "answer.csv":
            check(path.stat().st_size <= 5_000_000, "Превышен лимит 5 МБ")
        print(
            f"{name} | строк {df.height:,} | по 10: {(frame['n'] == 10).sum():,} | "
            f"пустых: {(frame['n'] == 0).sum():,} | байт {path.stat().st_size:,}",
            flush=True,
        )
    for name in names:
        (tmp / name).replace(output / name)


def run(data, output, fill=False):
    started = time.monotonic()
    output.mkdir(exist_ok=True, parents=True)
    history = pl.scan_parquet(data / "history.parquet").filter(pl.col(T) < 0)
    small, q = get_queries(data, history)
    q = q.with_columns((pl.struct(G).hash(seed=42) % BLOCKS).alias("block"))
    print(f"Запросы: {q.height:,}. Подготовка данных по регионам и категориям...", flush=True)
    with tempfile.TemporaryDirectory(dir=output, prefix="recsys_tmp_") as folder:
        tmp = Path(folder)
        contacts = prepare(data, tmp, history, q)
        pieces = []
        cat_schema = {c: q.schema[c] for c in G}
        cat_schema[I] = q.schema[A]
        week_schema = {**cat_schema, U: q.schema[U], T: pl.Int64, "fav": pl.Boolean}
        blocks = sorted(q["block"].unique())
        for idx, number in enumerate(blocks, 1):
            subset = q.filter(pl.col("block") == number)
            week = read_block(tmp / "week", number, week_schema)
            active = read_block(tmp / "catalog", number, cat_schema)
            pieces.append(recommend_block(subset, week, active, contacts, fill))
            del week, active
            print(
                f"Блок {idx}/{len(blocks)} | прошло {time.monotonic() - started:.0f} c", flush=True
            )
        write_output(small, q, pieces, tmp, output)
    print("Проверки пройдены. Готово.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Каскад рекомендаций по личной истории и связям между объявлениями (I2I)")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "baseline")
    parser.add_argument(
        "--fill", action="store_true", help="Дополнить выдачу популярными объявлениями"
    )
    args = parser.parse_args()
    run(args.data, args.output, args.fill)
