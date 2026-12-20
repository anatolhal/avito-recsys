"""Локальное сравнение CatBoost и каскада. CSV с ответами остаются прежними."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
from tempfile import TemporaryDirectory
import validate as v
from validate import p, pl, Q, U, A, I, T, KEY, G

import numpy as np
from catboost import CatBoostClassifier

DAY = p.DAY
HOUR = DAY // 24
AT = "anchor_view_offset_us"
TYPE = "event_type"
FEATURES = [
    "position", "personal_score", "views", "fav", "hours_ago", "span",
    "after_anchor", "gap", "anchor_age", "user_items", "user_favs",
    "users", "favorites", "messages", "message_rate", "favorite_rate",
    "last_day", "last_hour", "day_share", "item_age", "last_activity",
]
ROOT = Path(__file__).resolve().parent


def training_queries(history, cut, limit=8000):
    # Разметка для обучения. Для экономии оставляем группы покупателей,
    # где в следующие сутки было сообщение хотя бы по одной другой позиции.
    assert cut + DAY <= v.CUTOFF
    future = (history.filter((pl.col(TYPE) == "first_text_message") &
                            pl.col(T).is_between(cut, cut + DAY, closed="left"))
              .select(*KEY, I).drop_nulls().unique().collect(engine="streaming"))
    groups = future.group_by(KEY).agg(pl.col(I).min().alias("lo"), pl.col(I).max().alias("hi"))
    views = (history.filter((pl.col(TYPE) == "view") &
                           pl.col(T).is_between(cut - 6 * HOUR, cut, closed="left"))
             .select(*KEY, pl.col(I).alias(A), pl.col(T).alias(AT)).drop_nulls()
             .join(groups.lazy(), on=KEY, how="inner")
             .filter((pl.col(A) != pl.col("lo")) | (pl.col(A) != pl.col("hi")))
             .group_by(*KEY, A).agg(pl.col(AT).max())
             .collect(engine="streaming"))
    # Фиксированный отбор, независимый от порядка строк при чтении.
    q = (views.sort([pl.struct([*KEY, A]).hash(seed=42), *KEY, A])
         .head(limit).with_row_index(Q))
    # При проверке кандидата учитываем только идентификаторы покупателя и объявления.
    return q, future.select(U, I).unique()


def validation_queries(folder):
    labels = pl.read_parquet(folder / "val_labels.parquet").select(Q, I).unique()
    q = (pl.read_parquet(folder / "val_requests.parquet")
         .rename({"anchor_microcat_id": G[0], "anchor_region_id": G[1]})
         .join(labels, on=Q, how="semi"))
    truth = {req: set(ids) for req, ids in labels.group_by(Q).agg(I).iter_rows()}
    p.check(q[Q].n_unique() == q.height == len(truth) > 0, "Проверь файлы валидации")
    return q, truth


def make_features(pairs, q, week, messages):
    # Время внутри блока отсчитывается от конкретной границы. Все события до неё.
    own = (week.join(q.select(KEY).unique(), on=KEY, how="semi")
           .group_by(*KEY, I).agg(
               (~pl.col("fav")).sum().alias("views"), pl.col("fav").any(),
               pl.col(T).max().alias("last"), ((pl.col(T).max() - pl.col(T).min()) / HOUR).alias("span"))
           .with_columns((-pl.col("last") / HOUR).alias("hours_ago"))
           .with_columns(((1 + pl.col("views").cast(pl.Float64).log1p() +
                           3 * pl.col("fav").cast(pl.Float64)) /
                          (1 + pl.col("hours_ago") / 24)).alias("personal_score")))
    activity = own.group_by(KEY).agg(pl.len().alias("user_items"), pl.col("fav").sum().alias("user_favs"))

    # Число покупателей и свежесть интереса помогут сравнить даже
    # те объявления, которые получатель рекомендаций ещё не открывал.
    stats = (week.join(pairs.select(I).unique(), on=I, how="semi")
             .group_by(*G, I).agg(
                 pl.col(U).n_unique().alias("users"),
                 pl.col(U).filter(pl.col("fav")).n_unique().alias("favorites"),
                 (pl.col(T) >= -DAY).sum().alias("last_day"),
                 (pl.col(T) >= -HOUR).sum().alias("last_hour"),
                 (pl.col(T) >= -DAY).mean().alias("day_share"),
                 (-pl.col(T).min() / HOUR).alias("item_age"),
                 (-pl.col(T).max() / HOUR).alias("last_activity")))
    return (pairs.join(q.select(Q, *KEY, AT), on=Q)
            .join(own, on=[*KEY, I], how="left")
            .join(activity, on=KEY, how="left")
            .join(stats, on=[*G, I], how="left")
            .join(messages, on=[*G, I], how="left")
            .with_columns(pl.col("messages").fill_null(0),
                          (pl.col("last") >= pl.col(AT)).alias("after_anchor"),
                          ((pl.col("last") - pl.col(AT)).abs() / HOUR).alias("gap"),
                          (-pl.col(AT) / HOUR).alias("anchor_age"))
            .with_columns((pl.col("messages") / (10 + pl.col("users"))).alias("message_rate"),
                          (pl.col("favorites") / (10 + pl.col("users"))).alias("favorite_rate"))
            .select(Q, U, I, pl.col(FEATURES).cast(pl.Float32).fill_null(-1))
            .sort([Q, "position"]))


def blocks(history, q, cut, folder):
    p.check(q.height > 0, "Нет запросов на этой временной границе")
    p.check(q[AT].is_between(cut - 6 * HOUR, cut, closed="left").fill_null(False).all(),
            "У запросов другое окно времени")
    q = q.with_columns((pl.struct(G).hash(seed=42) % p.BLOCKS).alias("block"), pl.col(AT) - cut)
    # Сначала физически ограничиваем входные события прошлым.
    past = history.filter(pl.col(T) < cut)
    messages = (past.filter((pl.col(TYPE) == "first_text_message") & (pl.col(T) >= cut - 7 * DAY))
                .select(*G, I, U).drop_nulls().group_by(*G, I)
                .agg(pl.col(U).n_unique().alias("messages")).collect(engine="streaming"))
    schema = {U:q.schema[U], I:q.schema[A], **{g:q.schema[g] for g in G}, T:pl.Int64, "fav":pl.Boolean}
    with TemporaryDirectory(dir=folder, prefix="rank_tmp_") as tmp:
        # validate.prepare работает с фиксированной границей. Совмещаем её с текущей.
        shifted = past.with_columns(pl.col(T) - cut + v.CUTOFF)
        contacts = v.prepare(shifted, q, Path(tmp))
        for number in sorted(q["block"].unique()):
            part = q.filter(pl.col("block") == number)
            week = p.read_block(Path(tmp), number, schema)
            # Получаем ровно те же 100 кандидатов, что и при проверке каскада.
            rows = [(req, item, pos) for req, _, ids in v.candidates(part, week, contacts)
                    for pos, item in enumerate(ids, 1)]
            if rows:
                pairs = pl.DataFrame(rows, schema={Q:q.schema[Q], I:q.schema[A], "position":pl.Int32},
                                     orient="row")
                yield make_features(pairs, part, week, messages)
            del week, rows


def train(history, folder, days=(3, 2), limit=8000):
    xs, ys = [], []
    for day in days:
        cut = -day * DAY
        q, labels = training_queries(history, cut, limit)
        print(f"Обучение за {day} сут. до конца истории | запросов {q.height:,}", flush=True)
        for frame in blocks(history, q, cut, folder):
            # Будущие сообщения дают ответ 0 или 1 и не входят в признаки.
            frame = frame.join(labels.with_columns(pl.lit(1, dtype=pl.UInt8).alias("target")),
                               on=[U, I], how="left")
            xs.append(frame.select(FEATURES).to_numpy(order="c"))
            ys.append(frame["target"].fill_null(0).to_numpy())
    p.check(bool(xs), "На обучающих примерах нет кандидатов")
    x, y = np.concatenate(xs), np.concatenate(ys)
    del xs, ys
    print(f"Пар для обучения {len(y):,} | с сообщением {int(y.sum()):,}", flush=True)
    p.check(0 < y.sum() < len(y), "Для обучения нужны оба класса")
    # Число деревьев фиксируем заранее. Контрольный день не влияет на обучение.
    model = CatBoostClassifier(iterations=180, depth=6, learning_rate=0.09, l2_leaf_reg=4,
                               loss_function="Logloss", random_seed=42, thread_count=3,
                               allow_writing_files=False, verbose=60)
    model.fit(x, y)
    model.set_feature_names(FEATURES)
    return model


def evaluate(model, history, folder):
    q, truth = validation_queries(folder)
    print(f"Локальная проверка | запросов {len(truth):,}", flush=True)
    # Пустые списки тоже остаются в знаменателе.
    results = {req: [0., 0., 0.] for req in truth}
    gained = lost = 0
    for frame in blocks(history, q, v.CUTOFF, folder):
        scores = model.predict_proba(frame.select(FEATURES).to_numpy(order="c"), thread_count=3)[:, 1]
        grouped = (frame.with_columns(pl.Series("prob", scores)).group_by(Q).agg(
            pl.col(I).sort_by("position").alias("before"),
            pl.col(I).sort_by(["prob", "position"], descending=[True, False]).alias("after")))
        for req, before, after in grouped.iter_rows():
            base, recall = v.metric(before, truth[req])
            new, _ = v.metric(after, truth[req])
            results[req] = [base, new, recall]
            gained += base == 0 and new > 0
            lost += base > 0 and new == 0
    values = np.asarray(list(results.values()))
    base, new, recall = values.mean(axis=0)
    print(f"Каскад          NDCG@10 = {base:.6f}")
    print(f"CatBoost        NDCG@10 = {new:.6f}  разница {new-base:+.6f}")
    print(f"Общий Recall@100 = {recall:.6f}")
    print(f"В десятке появилось первое попадание у {gained} запросов, исчезло последнее у {lost}")
    print(f"По NDCG лучше у {(values[:, 1] > values[:, 0]).sum()}, хуже у {(values[:, 1] < values[:, 0]).sum()}")
    return base, new, recall


def main(root=ROOT):
    folder = root / "artifacts"
    history = pl.scan_parquet(root / "data" / "history.parquet")
    model = train(history, folder)
    evaluate(model, history, folder)
    path = folder / "ranker_experiment.cbm"
    model.save_model(str(path))
    print(f"Модель сохранена в {path.name}. CSV не изменялись.")


if __name__ == "__main__":
    main()
