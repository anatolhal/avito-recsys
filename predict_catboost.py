"""Рекомендации сохранённой модели. Запускать рядом с train_ranker.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import train_ranker as tr
from train_ranker import p, v, pl, Q, U, A, I, T, KEY, G

ROOT = Path(__file__).resolve().parent
BATCH = 2000  # Держим в памяти признаки максимум для 200 тысяч пар за раз.


def sources(q, week, active, denied):
    items = week.group_by(*KEY, I).agg(
        pl.col(T).max(), (~pl.col("fav")).sum().alias("views"), pl.col("fav").any()
    )
    # Опора может исчезнуть из каталога, но её прошлые связи всё ещё полезны.
    neighbors = p.similar(items, q.select(A, *G).unique(), active)
    valid = items.join(active, on=[I, *G], how="semi")
    score = (1 + pl.col("views").cast(pl.Float64).log1p() +
             3 * pl.col("fav").cast(pl.Int32)) / (1 - pl.col(T) / p.DAY)
    # Одно дополнительное место оставляем на случай удаления самой опоры.
    personal = (valid.join(q.select(KEY).unique(), on=KEY, how="semi")
                .join(denied, on=[U, I], how="anti").with_columns(score.alias("score"))
                .sort(["score", I], descending=[True, False])
                .group_by(KEY).agg(pl.col(I).head(101).alias("personal")))
    popular = (valid.group_by(*G, I).len().sort(["len", I], descending=[True, False])
               .group_by(G).agg(pl.col(I).head(100)))
    reserve = {(m, r): ids for m, r, ids in popular.iter_rows()}
    return personal, neighbors, reserve


def candidate_lists(q, personal, neighbors, reserve, blocked):
    joined = (q.join(personal, on=KEY, how="left")
              .join(neighbors, on=[A, *G], how="left")
              .select(Q, U, A, *G, "personal", "similar"))
    rows = []
    for req, user, anchor, m, r, own, near in joined.iter_rows():
        banned = blocked.get(user, ())
        ids = v.extend([], own, anchor, banned)
        ids = v.extend(ids, near, anchor, banned)
        ids = v.extend(ids, reserve.get((m, r)), anchor, banned)
        rows.append((req, ids))
    return pl.DataFrame(rows, schema={Q:q.schema[Q], I:pl.List(q.schema[A])}, orient="row")


def rank(model, lists, q, week, messages):
    # Номер позиции до пересортировки является одним из 21 признака.
    pairs = (lists.with_columns(
        pl.int_ranges(1, pl.col(I).list.len() + 1, dtype=pl.Int32).alias("position"))
        .explode([I, "position"], empty_as_null=False))
    if pairs.is_empty():
        return lists.rename({I: "ids"})
    groups = q.select(G).unique()
    # Оставляем историю всех покупателей в выбранных категориях и регионах.
    frame = tr.make_features(pairs, q, week.join(groups, on=G, how="semi"),
                             messages.join(groups, on=G, how="semi"))
    p.check(frame.height == pairs.height, "Ошибка при соединении признаков")
    scores = model.predict_proba(frame.select(tr.FEATURES).to_numpy(order="c"), thread_count=3)[:, 1]
    # При равенстве оценок сохраняем приоритет исходного каскада.
    top = (frame.with_columns(pl.Series("prob", scores)).group_by(Q)
           .agg(pl.col(I).sort_by(["prob", "position"], descending=[True, False])
                .head(10).alias("ids")))
    result = lists.join(top, on=Q, how="left", validate="1:1").with_columns(
        pl.col("ids").fill_null(pl.lit([], dtype=lists.schema[I])))
    p.check((result["ids"].list.len() == result[I].list.len().clip(upper_bound=10)).all(),
            "Изменилось количество рекомендаций")
    return result.select(Q, "ids")


def predict_block(model, queries, week, active, contacts, messages):
    # Внутри блока используем номер строки вместо длинного текстового request_id.
    q = queries.select(pl.col("row").alias(Q), *KEY, A, tr.AT).sort([*G, Q])
    denied = contacts.join(q.select(U).unique(), on=U, how="semi")
    blocked = {u: set(ids) for u, ids in denied.group_by(U).agg(I).iter_rows()}
    personal, neighbors, reserve = sources(q, week, active, denied)
    pieces = []
    for batch in q.iter_slices(n_rows=BATCH):
        lists = candidate_lists(batch, personal, neighbors, reserve, blocked)
        pieces.append(rank(model, lists, batch, week, messages))
    result = pl.concat(pieces)
    p.check(result.height == q.height and result[Q].n_unique() == q.height, "Потеряны запросы")
    p.check((result["ids"].list.n_unique() == result["ids"].list.len()).all(), "Есть повторы")
    pairs = (result.join(q, on=Q).explode("ids", empty_as_null=False).rename({"ids": I}))
    p.check(pairs.filter(pl.col(I) == pl.col(A)).is_empty(), "В списке есть опора")
    p.check(pairs.join(denied, on=[U, I], how="semi").is_empty(), "Обнаружен прошлый контакт")
    p.check(pairs.join(active, on=[I, *G], how="anti").is_empty(), "Ошибка проверки каталога")
    return result.select(
        pl.col(Q).alias("row"), pl.col("ids").list.len().alias("n"),
        pl.col("ids").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids")
    )


def main(root=ROOT):
    started = monotonic()
    data, output = root / "data", root / "ranked"
    path = root / "artifacts" / "ranker_experiment.cbm"
    p.check(path.is_file(), f"Нет модели {path}. Сначала запусти train_ranker.py")
    model = tr.CatBoostClassifier().load_model(str(path))
    p.check(model.feature_names_ == tr.FEATURES, "Признаки модели отличаются от train_ranker.py")
    output.mkdir(exist_ok=True)
    print("Модель загружена. Подготовка запросов и истории...", flush=True)
    history = pl.scan_parquet(data / "history.parquet").filter(pl.col(T) < 0)
    small, q = p.get_queries(data, history)
    q = q.with_columns((pl.struct(G).hash(seed=42) % p.BLOCKS).alias("block"))
    messages = (history.filter((pl.col(tr.TYPE) == "first_text_message") & (pl.col(T) >= -7 * p.DAY))
                .select(*G, I, U).drop_nulls().group_by(*G, I)
                .agg(pl.col(U).n_unique().alias("messages")).collect(engine="streaming"))
    cat_schema = {I:q.schema[A], **{g:q.schema[g] for g in G}}
    week_schema = {**cat_schema, U:q.schema[U], T:pl.Int64, "fav":pl.Boolean}
    with TemporaryDirectory(dir=output, prefix="recsys_tmp_") as folder:
        tmp = Path(folder)
        contacts = p.prepare(data, tmp, history, q)
        blocks = sorted(q["block"].unique())
        parts = []
        for idx, number in enumerate(blocks, 1):
            subset = q.filter(pl.col("block") == number)
            week = p.read_block(tmp / "week", number, week_schema)
            active = p.read_block(tmp / "catalog", number, cat_schema)
            msg = messages.join(subset.select(G).unique(), on=G, how="semi")
            parts.append(predict_block(model, subset, week, active, contacts, msg))
            del week, active, msg
            print(f"Блок {idx}/{len(blocks)} | прошло {monotonic()-started:.0f} с", flush=True)
        p.write_output(small, q, parts, tmp, output)
    print(f"Проверки пройдены. Файлы в {output} | всего {monotonic()-started:.0f} с", flush=True)


if __name__ == "__main__":
    main()
