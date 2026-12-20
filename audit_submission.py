"""Проверка отправленных решений и точное дополнение коротких списков каскада.

Запускать рядом с predict.py в исходной папке проекта. Входные файлы доступны
только для чтения. Результаты каждого запуска помещаются в новую папку artifacts.
"""

from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

from predict import (
    BLOCKS,
    DAY,
    A,
    G,
    I,
    Q,
    T,
    U,
    check,
    get_queries,
    pl,
    read_block,
    split_table,
    write_output,
)

ROOT = Path(__file__).resolve().parent
AT = "anchor_view_offset_us"
IG = [I, *G]
IDS = "item_ids"
PAIR = [U, A]


def read_csv(path, expected, report, label):
    check(path.is_file(), f"Нет файла {path}")
    if path.name == "answer.csv":
        check(path.stat().st_size <= 5_000_000, f"{label} превышает 5 МБ")
    with path.open("rb") as f:
        check(f.readline().rstrip(b"\r\n") == b"request_id,item_ids", f"{label}. Проверьте заголовок")
    d = pl.read_csv(path, infer_schema=False, encoding="utf8", empty_string_is_null=False)
    check(d.columns == [Q, IDS], f"{label}. Неверный состав столбцов")
    check(d.height == expected.height == d[Q].n_unique(), f"{label}. Неверное число строк или повтор запроса")
    check(d.join(expected.select(Q), on=Q, how="anti").is_empty(), f"{label}. Посторонний запрос")
    check(
        not d[IDS].null_count() and d[IDS].str.contains(r"^(?:-?[0-9]+(?: -?[0-9]+)*)?$").all(),
        f"{label}. Проверьте разделители и числа",
    )
    # Пустые выдачи обязательны в диагностике. Оставляем их отдельными строками.
    d = d.with_columns(
        pl.col(IDS).str.extract_all(r"-?[0-9]+").cast(pl.List(expected.schema[A])).alias("ids")
    )
    n = pl.col("ids").list.len()
    check(
        d.filter((n > 10) | (n != pl.col("ids").list.n_unique())).is_empty(),
        f"{label}. Дубликаты или больше 10",
    )
    d = d.with_columns(n.alias("n"))
    report(
        f"{label} | строк {d.height:,} | по 10 {(d['n'] == 10).sum():,} | короче {(d['n'] < 10).sum():,} | "
        f"пусто {(d['n'] == 0).sum():,} | порядок запросов совпал {d[Q].equals(expected[Q])}"
    )
    return d.select(Q, "ids", "n")


def query_audit(history, q, small, cat, report):
    report("\nКАКИЕ ПРОСМОТРЫ ВОШЛИ В ЗАПРОСЫ")
    raw = (
        history.filter((pl.col("event_type") == "view") & (pl.col(T) >= -DAY // 4))
        .select(U, pl.col(I).alias(A), pl.col(T).alias(AT), *G)
        .sort([U, A, AT, *G])
        .unique(PAIR, keep="last")
        .collect(engine="streaming")
    )
    keys = [U, A, AT]
    test = q.join(small.select(Q), on=Q, how="semi")
    report(f"Пар за последние 6 часов {raw.height:,}, с известной группой {raw.drop_nulls().height:,}")
    for title, df in [("Расширенный набор", q), ("Stepik", test)]:
        freq = df.group_by(U).len()["len"]
        matched = df.join(raw, on=keys, how="semi").height
        report(
            f"{title} | время последнего просмотра совпадает {matched:,} из {df.height:,} | "
            f"запросов на покупателя, медиана {freq.median():.1f}, максимум {freq.max()}"
        )
    union = q.join(test.select(U).unique(), on=U, how="semi").height
    report(f"У покупателей Stepik в расширенном наборе {union:,} запросов, в малом {test.height:,}")
    raw = raw.drop_nulls()
    if not raw.height:
        report("Нет опор с известной группой в окне. Проверьте данные.")
        return
    marked = raw.join(
        q.select(keys).unique().with_columns(pl.lit(True).alias("included")), on=keys, how="left"
    ).with_columns(pl.col("included").fill_null(False))
    # Проверяем простые гипотезы о том, какие пары вошли в предоставленный набор.
    available = (
        cat.rename({I: A})
        .join(raw.select(A, *G).unique().lazy(), on=[A, *G], how="semi")
        .unique()
        .collect(engine="streaming")
        .with_columns(pl.lit(True).alias("active"))
    )
    contacted = (
        history.filter(pl.col("event_type") == "first_text_message")
        .select(U, pl.col(I).alias(A))
        .join(raw.select(PAIR).lazy(), on=PAIR, how="semi")
        .unique()
        .collect(engine="streaming")
        .with_columns(pl.lit(True).alias("contacted"))
    )
    flags = (
        marked.join(available, on=[A, *G], how="left")
        .join(contacted, on=PAIR, how="left")
        .with_columns(pl.col("active", "contacted").fill_null(False))
    )
    report("Включение в расширенный набор по свойствам опоры")
    for active, prior, count, inc in (
        flags.group_by("active", "contacted")
        .agg(pl.len(), pl.col("included").sum())
        .sort(["active", "contacted"])
        .iter_rows()
    ):
        report(
            f"  Есть в каталоге {int(active)}, уже писали {int(prior)} | {inc:,} из {count:,} ({inc / count:.1%})"
        )
    del available, contacted, flags
    agg = marked.group_by(U).agg(pl.len().alias("views"), pl.col("included").sum().alias("kept"))
    report(
        f"Покупателей со всеми парами {agg.filter(pl.col('views') == pl.col('kept')).height:,} | "
        f"с частью пар {agg.filter((pl.col('kept') > 0) & (pl.col('kept') < pl.col('views'))).height:,} | "
        f"без пар в расширенном наборе {agg.filter(pl.col('kept') == 0).height:,}"
    )
    for lo, hi in [(1, 1), (2, 5), (6, 10), (11, 20), (21, 50), (51, None)]:
        group = agg.filter(pl.col("views") >= lo)
        if hi is not None:
            group = group.filter(pl.col("views") <= hi)
        if not group.height:
            continue
        total = group["views"].sum()
        kept = group["kept"].sum()
        label = f"от {lo}" if hi is None else (str(lo) if lo == hi else f"от {lo} до {hi}")
        report(
            f"Уникальных опор {label} | покупателей {group.height:,} | отобрано {kept:,} из {total:,} ({kept / total:.1%})"
        )

    # Считаем точное совпадение наборов пар. Пересечение учитывает обе стороны ошибки.
    for title, by in [("по покупателю", [U]), ("по покупателю и группе", [U, *G])]:
        cap = q.group_by(by).len()["len"].max()
        counts = marked.group_by(by).agg(
            pl.len().alias("possible"), pl.col("included").sum().alias("observed")
        )
        same = counts.filter(pl.col("possible").clip(upper_bound=cap) == pl.col("observed")).height
        report(
            f"Лимит {cap} {title} | число запросов min(просмотры, лимит) совпало у {same:,} из {counts.height:,}"
        )
        ordered = marked.sort([*by, AT, A], descending=[False] * len(by) + [True, False])
        ranked = ordered.with_columns(pl.col(A).cum_count().over(by).alias("pos"))
        candidates = sorted({k for k in (1, 3, 5, 10, cap) if k <= cap})
        for k in candidates:
            first = ranked.filter(pl.col("pos") <= k)
            common = first["included"].sum()
            total = first.height + q.height - common
            report(
                f"  Последние {k} | совпало {common:,} | лишних {first.height - common:,} | "
                f"пропущено {q.height - common:,} | пересечение к объединению {common / total:.2%}"
            )
    report("При равных метках времени первым считается меньший идентификатор. Это проверка гипотез отбора.")
    report("Правильные ответы Stepik при этом неизвестны.")


def position_audit(history, main, extras, report):
    report("\nСОСТАВ ПЕРВОЙ ДЕСЯТКИ НА ЗАПРОСАХ STEPIK")
    lists = [("Каскад", main), *extras]
    keys = [U, *IG]
    pool = (
        pl.concat([df.select(*G, U, "ids") for _, df in lists])
        .explode("ids", empty_as_null=False)
        .rename({"ids": I})
        .unique()
    )
    seen = (
        history.filter((pl.col(T) >= -7 * DAY) & pl.col("event_type").is_in(["view", "favorite"]))
        .select(*keys, pl.col("event_type").eq("favorite").alias("favorite"))
        .join(pool.lazy(), on=keys, how="semi")
        .group_by(keys)
        .agg(pl.col("favorite").any())
        .collect(engine="streaming")
    )
    for title, df in lists:
        pairs = (
            df.select(U, *G, "ids", pl.int_ranges(1, pl.col("ids").list.len() + 1).alias("position"))
            .explode(["ids", "position"], empty_as_null=False)
            .rename({"ids": I})
        )
        if not pairs.height:
            report(title + " | нет рекомендаций")
            continue
        hits = pairs.join(seen, on=keys, how="inner")
        first = pairs.filter(pl.col("position") == 1).height
        top = hits.filter(pl.col("position") == 1)
        report(
            f"{title} | с личным действием за неделю {hits.height / pairs.height:.1%} позиций | "
            f"на первом месте {top.height / first:.1%} | из избранного на первом месте {top['favorite'].sum() / first:.1%}"
        )


def verify(rows, active, contacts, tag):
    pairs = rows.select(U, A, *G, "ids").explode("ids", empty_as_null=False).rename({"ids": I})
    check(pairs.filter(pl.col(I) == pl.col(A)).is_empty(), f"{tag}. Найдена опора в выдаче")
    check(pairs.join(contacts, on=[U, I], how="semi").is_empty(), f"{tag}. Найдено прежнее сообщение")
    check(
        pairs.join(active, on=IG, how="anti").is_empty(), f"{tag}. Объявление отсутствует в группе каталога"
    )


def complete(rows, active, contacts, popularity):
    # Только для коротких списков берём ВСЕ объявления нужной группы из каталога.
    # Число уникальных покупателей за доступную историю используется лишь для порядка.
    out = []
    short = rows.filter(pl.col("n") < 10)
    if short.height == 0:
        return out
    pool = (
        active.join(short.select(G).unique(), on=G, how="semi")
        .unique()
        .join(popularity, on=IG, how="left")
        .with_columns(pl.col("buyers").fill_null(0))
        .sort(["buyers", "latest", I], descending=[True, True, False], nulls_last=True)
    )
    for idx, user, anchor, m, r, current, is_test in short.select(
        "row", U, A, *G, "ids", "is_test"
    ).iter_rows():
        group = pool.filter((pl.col(G[0]) == m) & (pl.col(G[1]) == r))
        past = contacts.filter(pl.col(U) == user).select(I)
        allowed = group.filter(pl.col(I) != anchor).join(past, on=I, how="anti", maintain_order="left")
        more = allowed.filter(~pl.col(I).is_in(current)).head(10 - len(current))[I].to_list()
        new = current + more
        check(len(new) == min(10, allowed.height) == len(set(new)), "Ошибка дополнения")
        check(new[: len(current)] == current, "Исходный порядок изменился")
        out.append((idx, new, is_test, len(current), allowed.height))
    return out


def describe(fixes, report):
    report("\nПОЛНЫЙ КАТАЛОГ И КОРОТКИЕ СПИСКИ КАСКАДА")
    for title, subset in [("Stepik", [x for x in fixes if x[2]]), ("Расширенный набор", fixes)]:
        improved = sum(len(row[1]) > row[3] for row in subset)
        impossible = sum(row[4] < 10 for row in subset)
        report(
            f"{title} | коротких {len(subset):,} | дополнено {improved:,} | "
            f"стало полными {len(subset) - impossible:,} | в каталоге не хватает допустимых {impossible:,}"
        )
        distribution = {}
        for _, ids, _, before, available in subset:
            key = (before, len(ids), min(10, available))
            distribution[key] = distribution.get(key, 0) + 1
        for (old, new, limit), cnt in sorted(distribution.items()):
            report(
                f"  Было {old}, стало {new}, доступно {limit if limit < 10 else 'не менее 10'} | запросов {cnt}"
            )
    if any(row[4] < 10 for row in fixes):
        report(
            "Часть списков физически нельзя довести до 10 при заданных ограничениях. Недопустимых объявлений и повторов не добавляли."
        )


def run(root=ROOT):
    start = monotonic()
    data = root / "data"
    before = root / "filled"
    folder = root / "artifacts"
    folder.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="audit_", dir=folder))
    log = output / "audit.txt"
    print(f"Отчёт  {log}", flush=True)
    with log.open("w", encoding="utf-8-sig") as file:

        def report(text):
            print(text, flush=True)
            print(text, file=file, flush=True)

        try:
            history = pl.scan_parquet(data / "history.parquet").filter(pl.col(T) < 0)
            small, q = get_queries(data, history)
            report("ПРОВЕРКА СОХРАНЁННЫХ ФАЙЛОВ")
            main = read_csv(before / "answer.csv", small, report, "Каскад Stepik")
            full = read_csv(before / "answer_extra.csv", q, report, "Каскад расширенный")
            check(
                main.join(full, on=Q, validate="1:1").filter(pl.col("ids") != pl.col("ids_right")).is_empty(),
                "Два файла каскада не совпадают по общим запросам",
            )
            report("Два файла каскада согласованы.")
            q = q.with_columns((pl.struct(G).hash(seed=42) % BLOCKS).alias("block"))
            cat = pl.scan_parquet(data / "catalog.parquet").select(IG).drop_nulls()
            query_audit(history, q, small, cat, report)
            q = (
                q.join(full, on=Q, validate="1:1")
                .join(small.select(Q).with_columns(pl.lit(True).alias("is_test")), on=Q, how="left")
                .with_columns(pl.col("is_test").fill_null(False))
            )
            del full
            extras = []
            choices = [("Классификатор", root / "ranked" / "answer.csv")]
            candidates = sorted(
                folder.glob("ranker_trial_*/ranker/answer.csv"), key=lambda f: f.stat().st_mtime
            )
            if candidates:
                choices.append(("CatBoostRanker", candidates[-1]))
            report("\nДОПОЛНИТЕЛЬНЫЕ ПРОВЕРКИ МАЛЫХ CSV")
            test = q.filter(pl.col("is_test")).drop("ids", "n")
            for title, path in choices:
                if not path.is_file():
                    continue
                rank = read_csv(path, small, report, title)
                pairs = main.join(rank, on=Q, validate="1:1")
                same = pairs.filter(pl.col("ids") == pl.col("ids_right")).height
                sizes = pairs.filter(pl.col("n") != pl.col("n_right")).height
                first = pairs.filter(
                    pl.col("ids").list.first().eq_missing(pl.col("ids_right").list.first())
                ).height
                report(
                    f"{title} | совпал весь список {same:,} | совпала первая позиция {first:,} | "
                    f"длина отличается от каскада у {sizes:,}"
                )
                extras.append((title, test.join(rank, on=Q, validate="1:1")))
            position_audit(history, q.filter(pl.col("is_test")), extras, report)
            short = q.filter(pl.col("n") < 10)
            popularity = (
                history.filter(pl.col("event_type").is_in(["view", "favorite"]))
                .select(*IG, U, T)
                .drop_nulls()
                .join(short.select(G).unique().lazy(), on=G, how="semi")
                .group_by(IG)
                .agg(pl.col(U).n_unique().alias("buyers"), pl.col(T).max().alias("latest"))
                .collect(engine="streaming")
            )
            contacts = (
                history.filter(pl.col("event_type") == "first_text_message")
                .select(U, I)
                .drop_nulls()
                .join(q.select(U).unique().lazy(), on=U, how="semi")
                .unique()
                .collect(engine="streaming")
            )
            report("\nПРОВЕРКА КАТАЛОГА И СООБЩЕНИЙ")
            fixes = []
            with TemporaryDirectory(dir=output, prefix="temp_") as name:
                tmp = Path(name)
                groups = q.select(*G, "block").unique().lazy()
                split_table(cat.join(groups, on=G), tmp / "catalog")
                schema = {I: q.schema[A], **{g: q.schema[g] for g in G}}
                blocks = sorted(q["block"].unique())
                for j, b in enumerate(blocks, 1):
                    rows = q.filter(pl.col("block") == b)
                    active = read_block(tmp / "catalog", b, schema)
                    denied = contacts.join(rows.select(U).unique(), on=U, how="semi")
                    verify(rows, active, denied, "Каскад")
                    for title, frame in extras:
                        verify(frame.filter(pl.col("block") == b), active, denied, title)
                    changes = complete(rows, active, denied, popularity)
                    if changes:
                        fixed = pl.DataFrame(
                            [(i, ids) for i, ids, *_ in changes],
                            schema={"row": q.schema["row"], "ids": q.schema["ids"]},
                            orient="row",
                        )
                        verify(rows.drop("ids").join(fixed, on="row"), active, denied, "Дополнение")
                        fixes.extend(changes)
                    del active
                    if j % 8 == 0 or j == len(blocks):
                        print(f"Блок {j}/{len(blocks)}", flush=True)
                check(len(fixes) == short.height, "Ошибка числа проверенных коротких списков")
                report(
                    "В проверенных файлах нет опор, повторов, прежних контактов и объявлений вне группы каталога."
                )
                describe(fixes, report)
                if any(len(row[1]) > row[3] for row in fixes):
                    changes = pl.DataFrame(
                        [(i, ids) for i, ids, *_ in fixes],
                        schema={"row": q.schema["row"], "new": q.schema["ids"]},
                        orient="row",
                    )
                    result = (
                        q.select("row", "ids")
                        .join(changes, on="row", how="left", validate="1:1")
                        .with_columns(pl.coalesce("new", "ids").alias("ids"))
                        .select(
                            "row",
                            pl.col("ids").list.len().alias("n"),
                            pl.col("ids").list.eval(pl.element().cast(pl.String)).list.join(" ").alias(IDS),
                        )
                    )
                    dest = output / "completed"
                    dest.mkdir()
                    write_output(small, q, [result], tmp, dest)
                    report("Созданы отдельные копии в completed. Сохранены все исходные позиции.")
                else:
                    report("Дополнений нет. Новые CSV не создавались.")
            report(f"Готово за {monotonic() - start:.0f} с. Исходные данные и отправки не менялись.")
        except Exception as exc:
            report(f"Проверка прервана. {type(exc).__name__}  {exc}")
            raise
    print(f"Отчёт  {log}", flush=True)
    return output


if __name__ == "__main__":
    run()
