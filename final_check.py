"""Финальное сравнение на последнем просмотре в группе. Обучение и отправка не нужны.

Поместить рядом с ranker_trial.py и check_sessions.py в папке исходного проекта.
Сохранённые прогнозы остаются на месте. Для запуска нужны результаты ranker_trial.py.
"""

from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

import ranker_trial as trial
from catboost import CatBoostRanker
from ranker_trial import AT, KEY, A, Q, T, U, h, np, p, pl, s, v

ROOT = Path(__file__).resolve().parent
DAYS = (3, 6)
NAMES = ("Каскад", "Ranker", "Только при 10 личных", "Согласование")
BY = [*KEY, A, AT]


def last_in_group(history, cut):
    # Сначала выбираем опору, не используя сведения о будущих сообщениях.
    views = s.views(history, cut)
    rows = views.sort([*KEY, AT, A], descending=[False] * len(KEY) + [True, False]).unique(KEY, keep="first")
    p.check(rows.height == rows.select(KEY).n_unique(), "Повтор группы")
    return rows


def sample(hist):
    past = hist.filter(pl.col(T) < h.CUT)
    anchors = last_in_group(past, h.CUT)
    # Берём разметку предыдущего эксперимента для ВСЕХ пар, затем применяем
    # независимый от меток отбор. Запрос без цели не заменяем более ранней опорой.
    all_rows, truth = h.new_queries(hist, s.empty_pairs(hist), limit=2_147_483_647)
    selected = all_rows.join(anchors.select(BY), on=BY, how="semi").sort(Q)
    p.check(selected.height > 0, "Нет запросов с ответами")
    p.check(selected.height == selected.select(KEY).n_unique(), "Ошибка отбора запросов")
    labels = {n: truth[j] for n, j in enumerate(selected[Q])}
    q = selected.drop(Q).with_row_index(Q)
    return q, labels, anchors.height, all_rows.height


def agree(base, model):
    # Состав десятки каскада остаётся прежним. Приоритет каскада вдвое выше.
    # Вес позиции убывает так же, как при расчёте DCG. Равенство решает каскад.
    if len(base) < 10:
        return list(base)
    weights = dict(zip(model, v.DISCOUNTS))
    return sorted(base, key=lambda x: -(2 * v.DISCOUNTS[base.index(x)] + weights.get(x, 0.0)))


def compare(model, history, day, folder, report):
    hist = s.shifted(history, day)
    q, truth, n, pairs = sample(hist)
    report(
        f"\nЗа {day} сут. | групп {n:,} | пар с целью до отбора {pairs:,} | после отбора {q.height:,} | покупателей {q[U].n_unique():,}"
    )
    q = trial.add_block(q.with_columns(pl.col(AT) - h.CUT)).sort(Q)
    past = hist.filter(pl.col(T) < h.CUT)
    msg = trial.message_stats(past, h.CUT)
    _, schema = trial.schemas(q)
    metrics = np.full((q.height, len(NAMES)), np.nan)
    counts = np.full(q.height, -1, dtype=int)
    with TemporaryDirectory(dir=folder, prefix="local_") as name:
        tmp = Path(name)
        contacts = v.prepare(past, q, tmp)
        for block in sorted(q["block"].unique()):
            part = q.filter(pl.col("block") == block).drop("block")
            week = p.read_block(tmp, block, schema)
            pred = trial.predict_block(model, part, week, None, contacts, msg)
            for req, personal, base, rank, long in pred.select(
                Q, "n_own", "base", "ranker", "long_only"
            ).iter_rows():
                counts[req] = personal
                for j, ids in enumerate((base, rank, long, agree(base, rank))):
                    metrics[req, j] = v.metric(ids, truth[req])[0]
            del week
    p.check(np.isfinite(metrics).all() and (counts >= 0).all(), "Потеряны прогнозы")
    report(
        f"Без личных кандидатов среди запросов с целью {(counts == 0).mean():.1%} | от 10 личных {(counts >= 10).mean():.1%}"
    )
    baseline = metrics.mean(axis=0)[0]
    for title, val in zip(NAMES, metrics.mean(axis=0)):
        report(f"{title}  {val:.6f}  ({val - baseline:+.6f})")
    return metrics, q[U].to_numpy()


def decision(days, report):
    x = np.concatenate([a for a, _ in days])
    users = np.concatenate([u for _, u in days])
    _, mapping = np.unique(users, return_inverse=True)
    total = np.bincount(mapping)
    report(
        f"\nИтого {len(x):,} запросов с целью | покупателей {len(total):,} | NDCG@10 каскада {x[:, 0].mean():.6f}"
    )
    report("Разницы с каскадом. Интервалы 99% по покупателям, 2000 повторных выборок.")
    report("Это оценка на двух датах. Возможные отличия тестовых данных она не учитывает.")
    diff = x[:, 1:] - x[:, [0]]
    sums = np.stack([np.bincount(mapping, weights=d) for d in diff.T], axis=1)
    rng = np.random.default_rng(42)
    boot = np.empty((2000, diff.shape[1]))
    for k in range(len(boot)):
        ix = rng.integers(len(total), size=len(total))
        boot[k] = sums[ix].sum(axis=0) / total[ix].sum()
    lo, hi = np.quantile(boot, [0.005, 0.995], axis=0)
    eligible = []
    for j in range(1, len(NAMES)):
        gain = diff[:, j - 1].mean()
        report(
            f"{NAMES[j]} {x[:, j].mean():.6f} | разница {gain:+.6f} | [{lo[j - 1]:+.6f}, {hi[j - 1]:+.6f}]"
        )
        # Чистый Ranker уже проверен на Stepik. Рассматриваем лишь новые варианты.
        if (
            j in (2, 3)
            and lo[j - 1] > 0
            and gain >= 0.001
            and all((a[:, j] - a[:, 0]).mean() > 0 for a, _ in days)
        ):
            eligible.append((gain, j))
    return max(eligible)[1] if eligible else 0


def read_predictions(path, label):
    df = pl.read_csv(path, infer_schema=False, empty_string_is_null=False)
    p.check(df.columns == [Q, "item_ids"] and df[Q].n_unique() == df.height, f"Неверное содержимое {path}")
    return df.rename({"item_ids": label})


def verify_files(root, base, trial_folder, choice, folder, report):
    # Новые файлы строим только при убедительном локальном результате.
    data = root / "data"
    small = pl.read_parquet(data / "requests.parquet", columns=[Q])
    q = pl.read_parquet(data / "requests_extra.parquet", columns=[Q]).with_row_index("row")
    current = q.join(
        read_predictions(base / "answer_extra.csv", "original"), on=Q, validate="1:1", maintain_order="left"
    )
    key = "long_only" if choice == 2 else "ranker"
    current = current.join(
        read_predictions(trial_folder / key / "answer_extra.csv", "model"),
        on=Q,
        validate="1:1",
        maintain_order="left",
    )
    current = current.join(
        read_predictions(root / "filled" / "answer_extra.csv", "raw"),
        on=Q,
        validate="1:1",
        maintain_order="left",
    )
    p.check(current.height == q.height, "Не совпали запросы")
    for path, col in [(base, "original"), (trial_folder / key, "model"), (root / "filled", "raw")]:
        ref = read_predictions(path / "answer.csv", col)
        p.check(small.height == ref.height and small[Q].equals(ref[Q]), "Изменились запросы Stepik")
        p.check(ref.join(current, on=[Q, col], how="anti").is_empty(), f"Расхождение CSV в {path}")
    answers = []
    for original, model, raw in current.select("original", "model", "raw").iter_rows():
        start, rank, prior = original.split(), model.split(), raw.split()
        p.check(start[: len(prior)] == prior and len(rank) == len(prior), "Исходные файлы разных запусков")
        # Короткие списки всегда сохраняем с проверенными дополнениями.
        if len(prior) < 10:
            ids = start
        elif choice == 2:
            ids = rank
        else:
            ids = agree(start, rank)
        p.check(len(ids) == len(set(ids)) == len(start) <= 10, "Ошибка состава выдачи")
        if choice == 3:
            p.check(set(ids) == set(start), "Изменился состав десятки")
        answers.append(" ".join(ids))
    current = current.with_columns(pl.Series("item_ids", answers))
    changed = current.filter(pl.col("item_ids") != pl.col("original")).join(small, on=Q, how="semi").height
    report(f"В сравнении с дополненным каскадом изменились {changed:,} из {small.height:,} списков Stepik.")
    if not changed:
        report("Изменений на Stepik нет. Используйте каскад.")
        return
    part = current.select("row", pl.col("item_ids").str.count_matches(r"-?\d+").alias("n"), "item_ids")
    dest = folder / "candidate"
    dest.mkdir()
    with TemporaryDirectory(dir=folder) as tmp:
        p.write_output(small, q, [part], Path(tmp), dest)
    report(f"Отдельная пара файлов для проверки  {dest}")


def run(root=ROOT, days=DAYS):
    folder = root / "artifacts"
    modelpaths = sorted(folder.glob("ranker_trial_*/ranker.cbm"), key=lambda x: x.stat().st_mtime)
    p.check(bool(modelpaths), "Не найден ranker.cbm из ranker_trial.py. Используйте каскад.")
    target = modelpaths[-1]
    copies = sorted(folder.glob("audit_*/completed/answer.csv"), key=lambda x: x.stat().st_mtime)
    base = copies[-1].parent if copies else root / "filled"
    folder = Path(mkdtemp(prefix="last_group_", dir=folder))
    log = folder / "final.txt"
    print(f"Отчёт  {log}", flush=True)
    started = monotonic()
    with log.open("w", encoding="utf-8-sig") as file:

        def report(line):
            print(line, file=file, flush=True)
            print(line, flush=True)

        try:
            p.check(len(set(days)) == 2 and all(0 < d < 9 for d in days), "Проверьте даты")
            report("ПОСЛЕДНИЙ ПРОСМОТР В ГРУППЕ | ЛОКАЛЬНАЯ ПРОВЕРКА")
            report(
                "Одна опора на покупателя, микрокатегорию и регион за 6 часов. При равном времени берём меньший ID."
            )
            report(
                "Только запросы с целью. Доступность до среза приближённо определяется по событиям за неделю."
            )
            report(
                "Согласование сохраняет состав десятки и объединяет веса позиций каскада и модели в отношении 2 к 1."
            )
            report(
                "Новую выдачу строим при росте в оба дня, среднем приросте от 0,001 и нижней границе выше нуля."
            )
            report(f"Исходный каскад  {base}")
            model = CatBoostRanker().load_model(str(target))
            p.check(model.feature_names_ == s.FEATURES, "Нужна модель из ranker_trial.py")
            history = pl.scan_parquet(root / "data" / "history.parquet")
            scores = [compare(model, history, day, folder, report) for day in days]
            result = decision(scores, report)
            if result == 0:
                report("Нет уверенного преимущества новых вариантов. Оставить каскад.")
            else:
                report("Вариант для проверки  " + NAMES[result])
                verify_files(root, base, target.parent, result, folder, report)
            report(
                f"Готово за {monotonic() - started:.0f} с. Ничего не отправлялось, исходные файлы не менялись."
            )
        except Exception as exc:
            report(f"Ошибка  {exc}")
            raise
    print(f"Отчёт  {log}", flush=True)
    return folder


if __name__ == "__main__":
    run()
