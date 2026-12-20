"""Проверка каскада и новых источников без записи рекомендаций.

Запуск из исходной папки проекта в окружении с CatBoost и Polars 2.2.0.
В каталоге artifacts сохраняется только новый текстовый отчёт.
"""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import check_holdout as h
from check_holdout import AT, KEY, TYPE, A, G, I, Q, T, U, np, p, pl, v

ROOT = Path(__file__).resolve().parent
DAY, HOUR = p.DAY, p.DAY // 24
WINDOW = HOUR // 2
AG, IG = [A, *G], [I, *G]
METHODS = ["Каскад", "После опоры", "Рядом по времени", "Нормализация", "Личные с учётом времени"]
LIMIT = 12_000


def collect(lf):
    return lf.collect(engine="streaming")


def shifted(history, day):
    """Совмещаем нужный день с последними сутками, отбрасываем всё более позднее."""
    end = -(day - 1) * DAY
    return history.filter(pl.col(T) < end).with_columns(pl.col(T) - end)


def views(history, cut):
    return collect(
        history.filter((pl.col(TYPE) == "view") & pl.col(T).is_between(cut - 6 * HOUR, cut, closed="left"))
        .select(U, pl.col(I).alias(A), pl.col(T).alias(AT), *G)
        .sort([U, A, AT, *G])
        .unique([U, A], keep="last")
        .drop_nulls()
    )


def context_counts(req, own, label):
    """Сколько личных кандидатов останется после исключения опоры и старых контактов."""
    counts = own.group_by(KEY).len()
    anchors = own.rename({I: A}).with_columns(pl.lit(1).alias("remove"))
    return (
        req.join(counts, on=KEY, how="left")
        .join(anchors, on=[*KEY, A], how="left")
        .select(
            "idx", (pl.col("len").fill_null(0).cast(pl.Int64) - pl.col("remove").fill_null(0)).alias(label)
        )
    )


def personal_counts(history, cut, req, catalog=None):
    req = req.select(*KEY, A).with_row_index("idx")
    past = history.filter(pl.col(T) < cut)
    bans = (
        past.filter(pl.col(TYPE) == "first_text_message")
        .select(U, I)
        .join(req.lazy().select(U).unique(), on=U, how="semi")
        .unique()
    )
    own = collect(
        past.filter((pl.col(T) >= cut - 7 * DAY) & pl.col(TYPE).is_in(["view", "favorite"]))
        .select(*KEY, I)
        .drop_nulls()
        .join(req.lazy().select(KEY).unique(), on=KEY, how="semi")
        .unique()
        .join(bans, on=[U, I], how="anti")
    )
    result = context_counts(req, own, "week")
    if catalog is not None:
        # Каталог на конец истории используется только для описания реальных запросов.
        p.check(cut == 0, "Будущий каталог нельзя использовать для локальной оценки")
        active = collect(
            catalog.select(IG).drop_nulls().join(own.select(IG).unique().lazy(), on=IG, how="semi")
        )
        valid = own.join(active, on=IG, how="semi")
        result = result.join(context_counts(req, valid, "active"), on="idx", validate="1:1")
        p.check((result["active"] <= result["week"]).all(), "Ошибка учёта каталога")
    return result.sort("idx")


def compare_profiles(data, history, report):
    report("\nСРАВНЕНИЕ ЗАПРОСОВ")
    test = history.filter(pl.col(T) < 0)
    small, extra = p.get_queries(data, test)
    stepik = extra.join(small.select(Q), on=Q, how="semi")
    report(f"Stepik {stepik.height:,} | расширенный набор {extra.height:,}")
    for name, frame in [("Stepik", stepik), ("Расширенный", extra)]:
        report(
            f"{name} | покупателей {frame[U].n_unique():,} | "
            f"запросов на покупателя {frame.height / frame[U].n_unique():.2f} | "
            f"опора за последний час {(frame[AT] >= -HOUR).mean():.1%}"
        )
    test_views = views(test, 0)
    overlap = extra.join(test_views.select(U, A, AT), on=[U, A, AT], how="semi").height
    report(
        f"Уникальных пар с просмотром за последние 6 ч {test_views.height:,} | "
        f"в запросах с тем же последним временем {overlap:,} из {extra.height:,}"
    )
    del test_views, extra
    catalog = pl.scan_parquet(data / "catalog.parquet")
    counts = personal_counts(test, 0, stepik, catalog)
    a, b = counts["week"], counts["active"]
    report("Личные объявления без опоры и прежних контактов, все запросы Stepik")
    report(f"До каталога | без личных {(a == 0).mean():.1%} | не менее 10 {(a >= 10).mean():.1%}")
    report(f"С каталогом | без личных {(b == 0).mean():.1%} | не менее 10 {(b >= 10).mean():.1%}")
    report(
        f"Стало меньше вариантов {(a > b).mean():.1%} | исчезли все у {((a > 0) & (b == 0)).sum():,} | "
        f"мест в первой десятке освободилось {int((a.clip(0, 10) - b.clip(0, 10)).sum()):,}"
    )
    report("Эти места могут занять соседи или резерв. Тестовые ответы неизвестны.")
    return stepik.select(*KEY, A, AT)


def distribution(frame, col):
    return {k: n / frame.height for k, n in frame.group_by(col).len().iter_rows()}


def distance(a, b):
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys())


def local_profile(q, sample, stepik, history, report):
    count = personal_counts(
        history, h.CUT, pl.concat([q.select(*KEY, A), sample.select(*KEY, A)], how="vertical_relaxed")
    )["week"]
    for title, frame, personal in [
        ("Все типы запросов", sample, count[q.height :]),
        ("С ответами", q, count[: q.height]),
    ]:
        gaps = [distance(distribution(frame, g), distribution(stepik, g)) for g in G]
        report(
            f"{title} | n={frame.height:,} | опора за последний час "
            f"{(frame[AT] >= h.CUT - HOUR).mean():.1%} | без личных {(personal == 0).mean():.1%} | "
            f"не менее 10 {(personal >= 10).mean():.1%} | "
            f"расхождение со Stepik по категориям {gaps[0]:.1%}, по регионам {gaps[1]:.1%}"
        )


def near_lists(q, items, popularity):
    """Считаем исходные голоса и сглаженную нормализацию на тех же парах до отбора 150."""
    links = items.select(*KEY, I).rename({I: A}).join(q.select(AG).unique(), on=AG, how="semi").sort(A)
    pool = (
        items.select(*KEY, I, T)
        .join(links.select(KEY).unique(), on=KEY, how="semi")
        .sort([T, I], descending=[True, False])
        .group_by(KEY)
        .agg(pl.col(I).head(30))
        .explode(I, empty_as_null=False)
    )
    parts = []

    def add_part(batch):
        # Число покупателей опоры одинаково для всех её соседей и не меняет порядок.
        # Делим число общих покупателей на корень из популярности кандидата с добавкой 10.
        pairs = (
            batch.join(pool, on=KEY)
            .filter(pl.col(A) != pl.col(I))
            .group_by(*AG, I)
            .len()
            .join(popularity, on=IG)
            .with_columns((pl.col("len") / (pl.col("buyers") + 10.0).sqrt()).alias("norm"))
        )
        parts.append(
            pairs.group_by(AG).agg(
                pl.col(I).sort_by(["len", I], descending=[True, False]).head(p.NEIGHBORS).alias("base"),
                pl.col(I).sort_by(["norm", I], descending=[True, False]).head(p.NEIGHBORS).alias("norm"),
            )
        )

    start = n = 0
    for cnt in links.group_by(A, maintain_order=True).len()["len"]:
        if n and n + cnt > p.PAIR_BATCH:
            add_part(links.slice(start, n))
            start += n
            n = 0
        n += cnt
    if n:
        add_part(links.slice(start, n))
    if parts:
        return pl.concat(parts)
    return (
        q.head(0)
        .select(AG)
        .with_columns(pl.lit(None, dtype=pl.List(items.schema[I])).alias(name) for name in ["base", "norm"])
    )


def session_lists(q, week):
    """Для каждой опоры ищем близкие просмотры. Никаких сообщений или будущих событий."""
    anchors = q.select(AG).unique()
    clicks = week.filter(~pl.col("fav")).select(*KEY, I, T)
    groups = clicks.rename({I: A}).join(anchors, on=AG, how="semi").select(KEY).unique()
    # Порядок задаётся отдельно внутри каждой группы покупателя.
    clicks = (
        clicks.join(groups, on=KEY, how="semi")
        .unique()
        .sort([*KEY, T, I])
        .with_columns(pl.struct(KEY).rle_id().alias("gid"))
        .with_row_index("pos")
    )
    starts = (
        clicks.rename({I: A})
        .join(anchors, on=AG, how="semi")
        .select(*AG, U, "gid", pl.col("pos").cast(pl.Int64), pl.col(T).alias("t0"))
    )
    pairs = []
    for k in (-3, -2, -1, 1, 2, 3):
        at = starts.filter((pl.col("pos") + k).is_between(0, clicks.height - 1))
        other = clicks.select("gid", I, T)[(at["pos"] + k).cast(pl.UInt32)]
        # Совпадение gid не позволяет перескочить к другому пользователю или региону.
        # При равном времени направление неизвестно, такой просмотр не является переходом.
        part = (
            at.with_columns(other["gid"].alias("second"), other[I], other[T])
            .filter(
                (pl.col("second") == pl.col("gid"))
                & (pl.col(I) != pl.col(A))
                & ((pl.col(T) - pl.col("t0")).abs() <= WINDOW)
            )
            .select(*AG, I, U, (pl.col(T) > pl.col("t0")).alias("future"))
        )
        pairs.append(part)
    # От каждого покупателя не более одного голоса за пару и направление.
    votes = (
        pl.concat(pairs)
        .group_by(*AG, I, U)
        .agg(pl.col("future").any())
        .group_by(*AG, I)
        .agg(pl.len().alias("both"), pl.col("future").sum().alias("forward"))
    )

    def order(name):
        return (
            votes.filter(pl.col(name) > 0)
            .sort([name, I], descending=[True, False])
            .group_by(AG)
            .agg(pl.col(I).head(p.NEIGHBORS).alias(name))
        )

    return order("both").join(order("forward"), on=AG, how="left")


def variants(q, week, contacts):
    """Все списки используют одну и ту же недельную историю до границы."""
    denied = contacts.join(q.select(U).unique(), on=U, how="semi")
    blocks = dict(denied.group_by(U).agg(I).iter_rows())
    items = week.group_by(*KEY, I).agg(
        pl.col(T).max(), (~pl.col("fav")).sum().alias("views"), pl.col("fav").any()
    )
    popularity = items.group_by(IG).len(name="buyers")
    reserve = {
        (m, r): ids
        for m, r, ids in popularity.sort(["buyers", I], descending=[True, False])
        .group_by(G)
        .agg(pl.col(I).head(100))
        .iter_rows()
    }
    near = near_lists(q, items, popularity)
    sessions = session_lists(q, week)
    own = items.join(q.select(KEY).unique(), on=KEY, how="semi").join(denied, on=[U, I], how="anti")
    score = (1 + pl.col("views").cast(pl.Float64).log1p() + 3 * pl.col("fav").cast(pl.Int32)) / (
        1 - pl.col(T) / DAY
    )
    personal = (
        own.with_columns(score.alias("score"))
        .sort(["score", I], descending=[True, False])
        .group_by(KEY)
        .agg(pl.col(I).head(101), pl.col(T).head(101), pl.col("score").head(101))
    )
    joined = (
        q.join(personal, on=KEY, how="left")
        .join(near, on=AG, how="left")
        .join(sessions, on=AG, how="left")
        .select(Q, U, A, *G, AT, I, T, "score", "base", "both", "forward", "norm")
    )
    for req, u, a, m, r, at, ids, times, scores, raw, both, forward, norm in joined.iter_rows():
        banned = set(blocks.get(u, ()))
        popular = reserve.get((m, r), ())
        own_items = v.extend([], ids, a, banned)

        def finish(first, *parts, a=a, banned=banned, popular=popular):
            current = first
            for part in parts:
                current = v.extend(current, part, a, banned)
            return v.extend(current, popular, a, banned)

        baseline = finish(own_items, raw)
        # Сохраняем ту же формулу. Увеличиваем вес на 25% при близости к просмотру опоры.
        weighted = sorted(
            (-(s * (1.25 if abs(t - at) <= WINDOW else 1)), i)
            for i, t, s in zip(ids or [], times or [], scores or [])
        )
        timed = v.extend([], [i for _, i in weighted], a, banned)
        options = [
            baseline,
            finish(own_items, forward, raw),
            finish(own_items, both, raw),
            finish(own_items, norm),
            finish(timed, raw),
        ]
        p.check(
            baseline[:10] == p.cascade(a, (ids or [])[:11], raw, banned, popular),
            "Первые позиции отличаются от каскада",
        )
        for seq in options:
            p.check(
                len(set(seq)) == len(seq) <= 100 and a not in seq and not banned.intersection(seq),
                "Недопустимый кандидат",
            )
        yield req, options, len(own_items), (both, forward, norm)


def reachable(part, week, truth):
    # Отдельная диагностика после генерации. Метки не передаются в variants.
    labels = pl.DataFrame(
        [(req, i) for req in part[Q] for i in truth[req]],
        schema={Q: part.schema[Q], I: part.schema[A]},
        orient="row",
    )
    available = labels.join(part.select(Q, *G), on=Q).join(week.select(IG).unique(), on=IG, how="semi")
    return available[Q].unique().to_numpy()


def features(pairs, part, week, messages):
    # Одна строка на пару запроса и кандидата. Для пустых запросов оценка останется нулевой.
    cols = {
        Q: part.schema[Q],
        I: part.schema[A],
        "position": pl.Int32,
        "session_rank": pl.Int32,
        "next_rank": pl.Int32,
        "norm_rank": pl.Int32,
    }
    pair_df = pl.DataFrame(pairs, schema=cols, orient="row")
    x = h.tr.make_features(pair_df.select(Q, I, "position"), part, week, messages)
    p.check(x.height == pair_df.height, "Потеряны признаки")
    return x.join(pair_df.drop("position"), on=[Q, I], validate="1:1").sort([Q, "position"])


def add_pairs(req, baseline, rankings, pairs):
    ranks = [{i: n for n, i in enumerate(ids or (), 1)} for ids in rankings]
    pairs.extend((req, i, j, *(r.get(i, 0) for r in ranks)) for j, i in enumerate(baseline, 1))


def evaluate(history, q, truth, folder, report, ranker=None, training=False):
    """Готовим признаки из прошлого. Проверочные ответы нужны только для оценки."""
    q = q.sort(Q)
    p.check(
        q[Q].to_list() == list(range(q.height)) and all(truth.get(k) for k in q[Q]),
        "Проверьте запросы и разметку",
    )
    q = q.with_columns((pl.struct(G).hash(seed=42) % p.BLOCKS).alias("block"), pl.col(AT) - h.CUT)
    p.check(q[AT].is_between(-6 * HOUR, 0, closed="left").all(), "Ошибка времени опоры")
    count = len(METHODS) + int(ranker is not None)
    values = np.zeros((q.height, count, 2))
    obtainable = np.zeros(q.height, dtype=bool)
    personal = np.zeros(q.height, dtype=int)
    own_hit = np.zeros(q.height, dtype=bool)
    seen = set()
    learn = []
    use_model = training or ranker is not None
    past = history.filter(pl.col(T) < h.CUT)
    if use_model:
        messages = collect(
            past.filter((pl.col(TYPE) == "first_text_message") & (pl.col(T) >= h.CUT - 7 * DAY))
            .select(*G, I, U)
            .drop_nulls()
            .group_by(*G, I)
            .agg(pl.col(U).n_unique().alias("messages"))
        )
    schema = {U: q.schema[U], I: q.schema[A], **{g: q.schema[g] for g in G}, T: pl.Int64, "fav": pl.Boolean}
    with TemporaryDirectory(dir=folder, prefix="week_") as name:
        tmp = Path(name)
        banned = v.prepare(past, q, tmp)
        blocks = sorted(q["block"].unique())
        for n, b in enumerate(blocks, 1):
            part = q.filter(pl.col("block") == b)
            week = p.read_block(tmp, b, schema)
            pairs = []
            for req, lists, size, rankings in variants(part, week, banned):
                p.check(req not in seen, "Повтор запроса")
                seen.add(req)
                if use_model:
                    add_pairs(req, lists[0], rankings, pairs)
                if not training:
                    personal[req] = size
                    own_hit[req] = bool(truth[req].intersection(lists[0][:size]))
                    for j, seq in enumerate(lists):
                        values[req, j] = v.metric(seq, truth[req])
            if not training:
                obtainable[reachable(part, week, truth)] = True
            if pairs:
                msg = messages.join(part.select(G).unique(), on=G, how="semi")
                x = features(pairs, part, week, msg)
                if training:
                    labels = np.fromiter(
                        (i in truth[req] for req, i in x.select(Q, I).iter_rows()),
                        dtype=np.int8,
                        count=x.height,
                    )
                    # Группы без различий в метках не содержат пар для ранжирования.
                    x = x.with_columns(pl.Series("label", labels)).filter(
                        pl.col("label").min().over(Q) < pl.col("label").max().over(Q)
                    )
                    if x.height:
                        learn.append(x.select(Q, *FEATURES, "label"))
                else:
                    scores = ranker.predict(x.select(FEATURES).to_numpy(order="c"), thread_count=3)
                    ordered = (
                        x.with_columns(pl.Series("score", scores))
                        .group_by(Q)
                        .agg(pl.col(I).sort_by(["score", "position"], descending=[True, False]))
                    )
                    for req, seq in ordered.iter_rows():
                        values[req, -1] = v.metric(seq, truth[req])
                        p.check(values[req, -1, 1] == values[req, 0, 1], "Изменился состав сотни")
                del x
            if n % 8 == 0 or n == len(blocks):
                print(f"Блок {n}/{len(blocks)}", flush=True)
            del week, pairs
    p.check(len(seen) == q.height, "Потеряны запросы")
    if training:
        return learn
    miss = values[:, 0, 1] == 0
    outside = (values[:, 0, 0] == 0) & (~miss)
    p.check(not ((~miss) & (~obtainable)).any(), "Кандидат отсутствует в недельной истории")
    report(
        f"Первое попадание в десятке {(values[:, 0, 0] > 0).sum():,} | только на местах 11..100 "
        f"{outside.sum():,} | нет в сотне {miss.sum():,}"
    )
    report(
        f"Среди пропусков нет в недельной истории {(miss & ~obtainable).sum():,} | "
        f"доступны, но не попали в сотню {(miss & obtainable).sum():,}"
    )
    report(f"Даже без соседей есть попадание в личном списке до 100 у {own_hit.mean():.1%} запросов")
    report(
        f"Изменения только в списке соседей могут повлиять на десятку у {(personal < 10).mean():.1%} запросов"
    )
    for group, mask in [
        ("0", personal == 0),
        ("1..9", (personal > 0) & (personal < 10)),
        ("10 и больше", personal >= 10),
    ]:
        if mask.any():
            report(
                f"Личных {group} | запросов {mask.sum():,} | NDCG каскада "
                f"{values[mask, 0, 0].mean():.6f} | без попаданий в сотне {miss[mask].mean():.1%}"
            )
    return values, q[U].to_numpy()


FEATURES = [*h.tr.FEATURES, "session_rank", "next_rank", "norm_rank"]


def train(history, days, folder, limit, report):
    from catboost import CatBoostRanker

    chunks = []
    for day in [max(days) + 2, max(days) + 1]:
        report(f"\nОбучение на срезе за {day} сут. до конца истории")
        hist = shifted(history, day)
        q, truth = h.new_queries(hist, empty_pairs(history), limit=min(6000, limit))
        frames = evaluate(hist, q, truth, folder, report, training=True)
        for frame in frames:
            chunks.append(frame.with_columns((pl.col(Q).cast(pl.Int64) + day * limit).alias(Q)))
    p.check(chunks, "Нет групп с разными метками для обучения. Повторите без --ranker")
    frame = pl.concat(chunks).sort([Q, "position"])
    del chunks, frames
    report(f"Обучающих запросов с разными метками {frame[Q].n_unique():,} | пар {frame.height:,}")
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        depth=6,
        iterations=140,
        learning_rate=0.08,
        random_seed=42,
        thread_count=3,
        verbose=20,
        allow_writing_files=False,
    )
    model.fit(
        frame.select(FEATURES).to_numpy(order="c"), frame["label"].to_numpy(), group_id=frame[Q].to_numpy()
    )
    return model


def empty_pairs(history):
    schema = history.collect_schema()
    return pl.DataFrame(schema={U: schema[U], A: schema[I]})


def old_pairs(root, history):
    old = root / "artifacts" / "val_requests.parquet"
    if old.is_file():
        return pl.read_parquet(old, columns=[U, A]).unique()
    # В сборке GitHub вместо исходных запросов могут быть их номера.
    rows = root / "validation_rows.txt"
    if rows.is_file():
        idx = [int(i) for i in rows.read_text(encoding="utf-8").splitlines()]
        anchors = collect(
            history.filter(
                (pl.col(TYPE) == "view") & pl.col(T).is_between(h.CUT - 6 * HOUR, h.CUT, closed="left")
            )
            .select(U, pl.col(I).alias(A))
            .unique()
            .sort([U, A])
        )
        p.check(
            idx and len(set(idx)) == len(idx) and min(idx) >= 0 and max(idx) < anchors.height,
            "Номера строк не соответствуют истории",
        )
        return anchors[idx]
    return empty_pairs(history)


def table(values, users, methods, report, combined=False):
    report(f"{'Вариант':<25} NDCG@10   Recall@100   Разница   Новые / потери в 10   Новые / потери в 100")
    base = values[:, 0, :]
    for j, title in enumerate(methods):
        vj = values[:, j, :]
        d = vj[:, 0] - base[:, 0]
        gains = ((vj > 0) & (base == 0)).sum(axis=0)
        losses = ((vj == 0) & (base > 0)).sum(axis=0)
        report(
            f"{title:<25} {vj[:, 0].mean():.6f}  {vj[:, 1].mean():.6f}    {d.mean():+.6f}"
            f"    {gains[0]:5} / {losses[0]:<5}        {gains[1]:5} / {losses[1]:<5}"
        )
        if j and combined:
            lo, hi = h.buyer_interval(users, d)
            report(f"  95% интервал разницы NDCG по покупателям [{lo:+.6f}, {hi:+.6f}]")


def run(root, days, limit, with_model, report):
    data = root / "data"
    folder = root / "artifacts"
    folder.mkdir(exist_ok=True)
    for name in ("catalog", "requests", "requests_extra", "history"):
        p.check(
            (data / f"{name}.parquet").is_file(),
            f"Нет файла data/{name}.parquet. Запустите из recsys-project.",
        )
    history = pl.scan_parquet(data / "history.parquet")
    start = monotonic()
    report("СРАВНЕНИЕ КАНДИДАТОВ ДЛЯ AVITO")
    report(
        f"Polars {pl.__version__} | срезы за {', '.join(map(str, days))} сут. | до {limit:,} запросов на срез"
    )
    report("Правильные ответы известны только для локальных срезов. Stepik здесь не оценивается.")
    report("Просмотры рядом с опорой ищем среди трёх соседних с каждой стороны в пределах 30 минут.")
    report("Переходы учитывают только последующие просмотры внутри этого окна.")
    report("Нормализация делит число общих покупателей на корень из популярности кандидата с добавкой 10.")
    report("Личные с учётом времени получают надбавку 25% за действие в пределах 30 минут от опоры.")
    report("Варианты с соседями сохраняют личную часть списка. Последняя эвристика меняет её порядок.")
    report("Расхождение распределений измеряется половиной суммы абсолютных разностей долей.")
    start_day = history.select(pl.col(T).min()).collect().item()
    needed = max(days) + 7 + (2 if with_model else 0)
    p.check(
        start_day is not None and start_day <= -(needed - 1) * DAY,
        "История слишком короткая для этих дней и недельного окна",
    )
    stepik = compare_profiles(data, history, report)
    old = old_pairs(root, history) if 1 in days else empty_pairs(history)
    if 1 in days:
        report(f"Для исключения из последнего дня загружено пар первой выборки {old.height:,}")
        if old.is_empty():
            report("Исходная выборка не найдена. Состав запросов последнего дня может отличаться.")
    methods = METHODS + (["CatBoostRanker"] if with_model else [])
    model = train(history, days, folder, limit, report) if with_model else None
    if with_model:
        report("Модель обучена на более ранних днях. Она сортирует ту же сотню каскада.")
    all_values, all_users = [], []
    for day in days:
        report(f"\nСРЕЗ ЗА {day} СУТ. ДО КОНЦА ИСТОРИИ")
        hist = shifted(history, day)
        excluded = old if day == 1 else empty_pairs(history)
        q, truth = h.new_queries(hist, excluded, limit=limit)
        report(
            f"Запросов с ответами {q.height:,} | покупателей {q[U].n_unique():,} | "
            f"релевантных пар {sum(map(len, truth.values())):,}"
        )
        raw = views(hist, h.CUT)
        sample = raw.sort([pl.struct([U, A]).hash(seed=42), U, A]).head(limit)
        report(f"Всего пар с известной группой за 6 часов {raw.height:,}")
        del raw
        local_profile(q, sample, stepik, hist, report)
        values, users = evaluate(hist, q, truth, folder, report, ranker=model)
        table(values, users, methods, report)
        all_values.append(values)
        all_users.append(users)
        if day == 1 and limit == LIMIT and old.height == 20_000:
            ok = (
                q.height == 12000
                and q[U].n_unique() == 4112
                and sum(map(len, truth.values())) == 24405
                and f"{values[:, 0, 0].mean():.6f}" == "0.207137"
                and f"{values[:, 0, 1].mean():.6f}" == "0.457501"
            )
            report(
                "Исходная проверка воспроизведена."
                if ok
                else "ВНИМАНИЕ. Проверка не совпала с исходными 0.207137 и 0.457501. Проверьте версии и выборку."
            )
        report(f"Прошло {monotonic() - start:.0f} с")
    report("\nИТОГ ПО ВСЕМ ЗАПРОСАМ")
    report("Разница считается по NDCG@10 относительно каскада на тех же запросах.")
    report("Новые и потери означают появление первого и исчезновение последнего попадания.")
    table(np.concatenate(all_values), np.concatenate(all_users), methods, report, combined=True)
    report("\nИЗМЕНЕНИЕ NDCG@10 ПО ДНЯМ")
    report("Порядок срезов в сутках до конца истории  " + "   ".join(map(str, days)))
    for j, title in enumerate(methods[1:], 1):
        diff = [(val[:, j, 0] - val[:, 0, 0]).mean() for val in all_values]
        report(f"{title:<25} " + "   ".join(f"{d:+.6f}" for d in diff))
    winners = [
        name
        for j, name in enumerate(methods[1:], 1)
        if all((val[:, j, 0] - val[:, 0, 0]).mean() > 0 for val in all_values)
    ]
    if len(days) > 1:
        report("Прирост на каждой проверенной дате | " + (", ".join(winners) or "нет таких вариантов"))
    report("Интервалы исследовательские, без поправок на число сравнений и выбор дат.")
    report("Исторический каталог недоступен. Локально используется недельная активность.")
    report("Готово. Исходные ответы и модель не изменялись.")
    return all_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, nargs="+", default=[1, 4, 8], help="Дни локальной проверки")
    parser.add_argument("--limit", type=int, default=LIMIT, help="Лимит запросов на день")
    parser.add_argument(
        "--ranker", action="store_true", help="Дополнительно обучить и сравнить CatBoostRanker"
    )
    args = parser.parse_args()
    p.check(
        args.limit > 0 and min(args.days) > 0 and len(set(args.days)) == len(args.days),
        "Нужны разные положительные номера дней и положительный лимит",
    )
    target = ROOT / "artifacts"
    target.mkdir(exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", dir=target, prefix="sessions_", suffix=".txt", delete=False
    ) as out:

        def report(text):
            print(text, flush=True)
            print(text, file=out, flush=True)

        print(f"Отчёт  {out.name}", flush=True)
        try:
            run(ROOT, args.days, args.limit, args.ranker, report)
        except Exception as exc:
            report(f"Проверка прервана. {type(exc).__name__}  {exc}")
            raise
        print(f"\nОтчёт  {out.name}", flush=True)


if __name__ == "__main__":
    main()
