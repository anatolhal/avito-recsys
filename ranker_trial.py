"""Проверка CatBoostRanker по объёму личной истории и подготовка двух вариантов CSV.

Рядом нужны check_sessions.py и исходные модули проекта. Данные берутся из data.
Существующие файлы не перезаписываются. Передача данных по сети не используется.
"""

from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

import check_sessions as s
from check_sessions import AT, DAY, KEY, TYPE, A, G, I, Q, T, U, h, np, p, pl, v

ROOT = Path(__file__).resolve().parent
VALIDATION_DAYS = (2, 5, 7)
BATCH = 1500
NAMES = ("Нет личных", "От 1 до 9", "10 и больше")
VARIANTS = ("ranker", "long_only")


def message_stats(history, cut):
    return s.collect(
        history.filter(
            (pl.col(TYPE) == "first_text_message") & pl.col(T).is_between(cut - 7 * DAY, cut, closed="left")
        )
        .select(*G, I, U)
        .drop_nulls()
        .group_by(*G, I)
        .agg(pl.col(U).n_unique().alias("messages"))
    )


def sources(q, week, active, contacts):
    """Формируем только допустимые списки. При локальной оценке каталог не нужен."""
    denied = contacts.join(q.select(U).unique(), on=U, how="semi")
    blocks = {u: set(items) for u, items in denied.group_by(U).agg(I).iter_rows()}
    items = week.group_by(*KEY, I).agg(
        pl.col(T).max(), (~pl.col("fav")).sum().alias("views"), pl.col("fav").any()
    )
    valid = items if active is None else items.join(active, on=s.IG, how="semi")
    popularity = valid.group_by(s.IG).len(name="buyers")
    reserve = {
        (m, r): ids
        for m, r, ids in popularity.sort(["buyers", I], descending=[True, False])
        .group_by(G)
        .agg(pl.col(I).head(100))
        .iter_rows()
    }
    # Все просмотры участвуют в поиске связей. Отбираем доступные объявления до лимита 150.
    near = s.near_lists(q, items, popularity)
    sessions = s.session_lists(q, week)
    score = (1 + pl.col("views").cast(pl.Float64).log1p() + 3 * pl.col("fav").cast(pl.Int32)) / (
        1 - pl.col(T) / DAY
    )
    own = (
        valid.join(q.select(KEY).unique(), on=KEY, how="semi")
        .join(denied, on=[U, I], how="anti")
        .with_columns(score.alias("score"))
        .sort(["score", I], descending=[True, False])
        .group_by(KEY)
        .agg(pl.col(I).head(101).alias("own"))
    )
    joined = (
        q.join(own, on=KEY, how="left")
        .join(near, on=s.AG, how="left")
        .join(sessions, on=s.AG, how="left")
        .sort([*G, Q])
    )
    p.check(joined.height == q.height, "Неверное число запросов после объединения")
    return joined, blocks, reserve


def score_batch(model, batch, blocks, reserve, week, messages):
    pairs, rows = [], []
    cols = [Q, U, A, *G, "own", "base", "both", "forward", "norm"]
    for req, u, a, m, r, ids, near, both, forward, norm in batch.select(cols).iter_rows():
        ban = blocks.get(u, ())
        popular = reserve.get((m, r), ())
        own = v.extend([], ids, a, ban)
        pool = v.extend(v.extend(own, near, a, ban), popular, a, ban)
        p.check(pool[:10] == p.cascade(a, (ids or [])[:11], near, ban, popular), "Нарушен порядок каскада")
        p.check(
            len(pool) == len(set(pool)) <= 100 and not set(pool).intersection(ban) and a not in pool,
            "Недопустимый кандидат",
        )
        rows.append((req, len(own), pool[:10]))
        s.add_pairs(req, pool, (both, forward, norm), pairs)
    dtype = pl.List(batch.schema[A])
    base = pl.DataFrame(rows, schema={Q: batch.schema[Q], "n_own": pl.UInt32, "base": dtype}, orient="row")
    if not pairs:
        return base.with_columns(pl.col("base").alias("ranker"))
    q = batch.select(Q, *KEY, A, AT)
    groups = q.select(G).unique()
    # Все 24 признака и их порядок совпадают с check_sessions.py.
    x = s.features(pairs, q, week.join(groups, on=G, how="semi"), messages.join(groups, on=G, how="semi"))
    del pairs
    scores = model.predict(x.select(s.FEATURES).to_numpy(order="c"), thread_count=3)
    p.check(np.isfinite(scores).all(), "Некорректные оценки модели")
    top = (
        x.with_columns(pl.Series("pred", scores))
        .group_by(Q)
        .agg(pl.col(I).sort_by(["pred", "position"], descending=[True, False]).head(10).alias("ranker"))
    )
    return base.join(top, on=Q, how="left", validate="1:1").with_columns(
        pl.col("ranker").fill_null(pl.lit([], dtype=dtype))
    )


def predict_block(model, q, week, active, contacts, messages):
    joined, blocks, reserve = sources(q, week, active, contacts)
    rows = pl.concat(
        [score_batch(model, b, blocks, reserve, week, messages) for b in joined.iter_slices(BATCH)]
    )
    # Заранее фиксируем второй вариант. Меняем порядок только при полной личной десятке.
    rows = rows.with_columns(
        pl.when(pl.col("n_own") >= 10).then(pl.col("ranker")).otherwise(pl.col("base")).alias("long_only")
    )
    p.check(rows.height == q.height == rows[Q].n_unique(), "Потеряны запросы")
    for col in ["base", "ranker"]:
        n = pl.col(col).list.len()
        p.check(
            rows.filter(
                (n != pl.col(col).list.n_unique()) | (n > 10) | (n != pl.col("base").list.len())
            ).is_empty(),
            "Ошибка длины списка",
        )
        pairs = (
            rows.select(Q, col)
            .join(q.select(Q, U, A, *G), on=Q)
            .explode(col, empty_as_null=False)
            .rename({col: I})
        )
        p.check(pairs.filter(pl.col(I) == pl.col(A)).is_empty(), "В выдаче есть опора")
        p.check(pairs.join(contacts, on=[U, I], how="semi").is_empty(), "В выдаче есть прежний контакт")
        if active is not None:
            p.check(pairs.join(active, on=s.IG, how="anti").is_empty(), "Объявление отсутствует в каталоге")
    return rows


def schemas(q):
    cat = {I: q.schema[A], **{g: q.schema[g] for g in G}}
    return cat, {**cat, U: q.schema[U], T: pl.Int64, "fav": pl.Boolean}


def add_block(q):
    return q.with_columns((pl.struct(G).hash(seed=42) % p.BLOCKS).alias("block"))


def segment(n):
    return 0 if n == 0 else (1 if n < 10 else 2)


def validate_day(model, history, day, folder, limit, report):
    # Убираем всё, что произошло после выбранных контрольных суток.
    hist = s.shifted(history, day)
    q, truth = h.new_queries(hist, s.empty_pairs(hist), limit=limit)
    q = add_block(q.with_columns(pl.col(AT) - h.CUT)).sort(Q)
    p.check(q[AT].is_between(-6 * s.HOUR, 0, closed="left").all(), "Ошибка времени опоры")
    p.check(q[Q].to_list() == list(range(q.height)), "Некорректная нумерация")
    past = hist.filter(pl.col(T) < h.CUT)
    msg = message_stats(past, h.CUT)
    _, wk_schema = schemas(q)
    records = []
    with TemporaryDirectory(dir=folder, prefix="week_") as name:
        tmp = Path(name)
        contacts = v.prepare(past, q, tmp)
        for block in sorted(q["block"].unique()):
            part = q.filter(pl.col("block") == block).drop("block")
            week = p.read_block(tmp, block, wk_schema)
            preds = predict_block(model, part, week, None, contacts, msg)
            for req, n, base, rank in preds.select(Q, "n_own", "base", "ranker").iter_rows():
                b = v.metric(base, truth[req])[0]
                r = v.metric(rank, truth[req])[0]
                records.append((req, segment(n), b, r, r if n >= 10 else b))
            del week
    p.check(len(records) == q.height == len({r[0] for r in records}), "Ошибка покрытия запросов")
    metrics = np.asarray(sorted(records), dtype=float)[:, 1:]
    report(f"\nЗа {day} сут. до конца | {q.height:,} запросов с ответами | {q[U].n_unique():,} покупателей")
    show(metrics, q[U].to_numpy(), report, ci=False)
    return metrics, q[U].to_numpy()


def show(x, users, report, ci):
    report("Группа          Запросы   Каскад    Ranker    Разница   Только при 10+   Разница")
    for j, title in [(-1, "Все"), *enumerate(NAMES)]:
        mask = np.ones(len(x), dtype=bool) if j < 0 else x[:, 0] == j
        if not mask.any():
            report(f"{title} | нет запросов")
            continue
        vals = x[mask]
        b, r, l = vals[:, 1:].mean(axis=0)
        report(f"{title:<14} {mask.sum():>6,}   {b:.6f}  {r:.6f}  {r - b:+.6f}    {l:.6f}     {l - b:+.6f}")
        if ci:
            for k, name in [(2, "Ranker"), (3, "Только при 10+")] if j < 0 else [(2, "Ranker")]:
                d = vals[:, k] - vals[:, 1]
                low, high = h.buyer_interval(users[mask], d)
                report(
                    f"  {name} | 95% интервал разницы [{low:+.6f}, {high:+.6f}] | "
                    f"лучше {(d > 0).sum():,} | хуже {(d < 0).sum():,}"
                )


def csv_part(df, col):
    return df.select(
        pl.col(Q).alias("row"),
        pl.col(col).list.len().alias("n"),
        pl.col(col).list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids"),
    )


def output(model, history, data, folder, report):
    hist = history.filter(pl.col(T) < 0)
    small, q = p.get_queries(data, hist)
    q = add_block(q)
    msg = message_stats(hist, 0)
    cat_schema, wk_schema = schemas(q)
    report(f"\nПОДГОТОВКА CSV | запросов Stepik {small.height:,} | расширенных {q.height:,}")
    pieces = {key: [] for key in VARIANTS}
    small_base = []
    step_rows = q.join(small.select(Q), on=Q, how="semi").select("row", Q)
    with TemporaryDirectory(dir=folder, prefix="inference_") as name:
        tmp = Path(name)
        contacts = p.prepare(data, tmp, hist, q)
        blocks = sorted(q["block"].unique())
        for index, b in enumerate(blocks, 1):
            part = q.filter(pl.col("block") == b).select(pl.col("row").alias(Q), *KEY, A, AT)
            wk = p.read_block(tmp / "week", b, wk_schema)
            active = p.read_block(tmp / "catalog", b, cat_schema)
            batch_msg = msg.join(part.select(G).unique(), on=G, how="semi")
            denied = contacts.join(part.select(U).unique(), on=U, how="semi")
            df = predict_block(model, part, wk, active, denied, batch_msg)
            for key in VARIANTS:
                pieces[key].append(csv_part(df, key))
            sample = df.join(step_rows.select(pl.col("row").alias(Q)), on=Q, how="semi")
            small_base.append(
                csv_part(sample, "base").join(sample.select(pl.col(Q).alias("row"), "n_own"), on="row")
            )
            del wk, active, df
            print(f"Блок {index}/{len(blocks)}", flush=True)
        baseline = pl.concat(small_base).join(step_rows, on="row", validate="1:1")
        p.check(baseline.height == small.height, "Пропущены запросы Stepik")
        previous = data.parent / "filled" / "answer.csv"
        if previous.is_file():
            old = pl.read_csv(
                previous, schema_overrides={Q: pl.String, "item_ids": pl.String}, empty_string_is_null=False
            )
            check = baseline.join(old, on=Q, validate="1:1")
            same = check.filter(pl.col("item_ids") == pl.col("item_ids_right")).height
            report(f"Совпадение базового каскада с filled/answer.csv | {same:,} из {small.height:,}")
            if same != small.height or old.height != small.height:
                report("Внимание. Есть расхождения с прошлым CSV. Сравните набор и версию проекта.")
        for key in VARIANTS:
            dest = folder / key
            dest.mkdir()
            p.write_output(small, q, pieces[key], tmp, dest)
            new = pl.read_csv(
                dest / "answer.csv",
                schema_overrides={Q: pl.String, "item_ids": pl.String},
                empty_string_is_null=False,
            )
            test = baseline.join(new, on=Q, validate="1:1")
            p.check(test.height == small.height, "Ошибка в файле Stepik")
            changed = test.filter(pl.col("item_ids") != pl.col("item_ids_right"))
            if key == "long_only":
                p.check(changed.filter(pl.col("n_own") < 10).is_empty(), "Затронута короткая история")
            report(
                f"{key} | изменилось списков Stepik {changed.height:,} из {test.height:,} | "
                f"размер answer.csv {(dest / 'answer.csv').stat().st_size:,} байт"
            )
            report(
                f"  Из них с 0 личных {changed.filter(pl.col('n_own') == 0).height:,}, "
                f"с 1..9 личными {changed.filter(pl.col('n_own').is_between(1, 9)).height:,}, "
                f"с 10 и более {changed.filter(pl.col('n_own') >= 10).height:,}"
            )


def run(root=ROOT, limit=12000):
    from catboost import CatBoostRanker

    start = monotonic()
    data = root / "data"
    for filename in ["history", "catalog", "requests", "requests_extra"]:
        p.check(
            (data / f"{filename}.parquet").is_file(), f"Проверьте папку data. Отсутствует {filename}.parquet"
        )
    parent = root / "artifacts"
    parent.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="ranker_trial_", dir=parent))
    path = folder / "report.txt"
    print(f"Отчёт  {path}", flush=True)
    with path.open("w", encoding="utf-8-sig") as file:

        def report(line):
            print(line, file=file, flush=True)
            print(line, flush=True)

        report("ПОВТОРНАЯ ПРОВЕРКА CATBOOSTRANKER")
        report("Метрика NDCG@10. Разница рассчитана с каскадом на тех же запросах.")
        report("Для варианта long_only модель применяется только при наличии хотя бы 10 личных кандидатов.")
        report("Первичные срезы за 1, 4 и 8 суток в новую оценку не входят.")
        try:
            history = pl.scan_parquet(data / "history.parquet")
            # check_sessions обучает за max(дни)+2 и max(дни)+1.
            # Сохраняем те же границы обучения, что в первом отчёте.
            p.check(max(VALIDATION_DAYS) < 9, "Обучение пересекается с проверкой")
            model = s.train(history, (1, 4, 8), folder, limit, report)
            model.set_feature_names(s.FEATURES)
            target = folder / "ranker.cbm"
            model.save_model(str(target))
            model = CatBoostRanker().load_model(str(target))
            p.check(model.feature_names_ == s.FEATURES, "Неверный порядок признаков")
            report(f"Модель сохранена, прошло {monotonic() - start:.0f} с")
            results = [validate_day(model, history, day, folder, limit, report) for day in VALIDATION_DAYS]
            x = np.concatenate([a for a, _ in results])
            users = np.concatenate([u for _, u in results])
            report(f"\nИТОГ ПО НОВЫМ ДНЯМ | запросов {len(x):,}")
            show(x, users, report, ci=True)
            report(
                "Интервалы по покупателям, 1000 повторных выборок. Не учитывают выбор дат и множественные сравнения."
            )
            report("Группы определены после исключения опоры и прежних контактов.")
            report("Локальная доступность оценена по активности за неделю, при выдаче применяется каталог.")
            report("Скрытые ответы Stepik недоступны. Локальные метрики не являются прогнозом балла.")
            report(f"Локальная проверка завершена за {monotonic() - start:.0f} с")
            output(model, history, data, folder, report)
            report(f"\nПРОВЕРКИ ЗАВЕРШЕНЫ | всего {monotonic() - start:.0f} с")
            report("Для каждого варианта созданы answer.csv и answer_extra.csv. Отправки не было.")
        except Exception as exc:
            report(f"Запуск не завершён. {type(exc).__name__}  {exc}")
            raise
    print(f"Отчёт  {path}", flush=True)
    return folder


if __name__ == "__main__":
    run()
