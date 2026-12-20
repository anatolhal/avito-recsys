"""Повторная локальная проверка на других запросах. Модель и CSV не меняются."""
from pathlib import Path
import train_ranker as tr
from train_ranker import pl, np, p, v, Q, U, A, I, T, AT, TYPE, KEY, G

CUT = v.CUTOFF
LIMIT = 12_000
ROOT = Path(__file__).resolve().parent


def future_targets(history):
    # Сообщения последнего дня нужны только для отбора оцениваемых запросов
    # и расчёта метрик. Модель получит историю, обрезанную до начала дня.
    past = history.filter(pl.col(T) < CUT)
    future = (history.filter((pl.col(TYPE) == "first_text_message") &
                             pl.col(T).is_between(CUT, 0, closed="left"))
              .select(U, I).drop_nulls().unique().collect(engine="streaming"))
    # Для объявлений с сообщением восстанавливаем последние известные характеристики.
    meta = (past.select(I, *G, T).join(future.select(I).unique().lazy(), on=I, how="semi")
            .sort([I, T, *G]).unique(subset=I, keep="last").drop_nulls()
            .select(I, *G).collect(engine="streaming"))
    previous = (past.filter(pl.col(TYPE) == "first_text_message").select(U, I)
                .join(future.lazy(), on=[U, I], how="semi").collect(engine="streaming"))
    answers = (future.join(previous, on=[U, I], how="anti").join(meta, on=I)
               .group_by(KEY).agg(pl.col(I).alias("targets")))
    return answers


def new_queries(history, old, limit=LIMIT):
    answers = future_targets(history)
    past = history.filter(pl.col(T) < CUT)
    # Для каждой пары покупателя и объявления берём последний просмотр. Старые пары исключаем.
    views = (past.filter((pl.col(TYPE) == "view") & (pl.col(T) >= CUT - 6 * tr.HOUR))
             .select(U, pl.col(I).alias(A), *G, pl.col(T).alias(AT))
             .join(answers.select(U).unique().lazy(), on=U, how="semi")
             .join(old.select(U, A).lazy(), on=[U, A], how="anti")
             .sort([U, A, AT, *G]).unique(subset=[U, A], keep="last").drop_nulls()
             .collect(engine="streaming"))
    sample = (views.join(answers, on=KEY)
              .filter((pl.col("targets").list.len() > 1) |
                      (pl.col("targets").list.first() != pl.col(A)))
              .sort([pl.struct([U, A]).hash(seed=2026), U, A]).head(limit)
              .with_row_index(Q))
    truth = {req: set(ids) - {anchor} for req, anchor, ids in sample.select(Q, A, "targets").iter_rows()}
    q = sample.drop("targets")
    p.check(q.height > 0 and all(truth.values()), "Нет новых запросов с ответами")
    p.check(q.join(old, on=[U, A], how="semi").is_empty(), "Пересечение со старой проверкой")
    return q, truth


def buyer_interval(users, gains):
    # У одного покупателя может быть много похожих запросов.
    # При повторных выборках берём все его запросы вместе.
    _, codes = np.unique(users, return_inverse=True)
    counts = np.bincount(codes)
    totals = np.bincount(codes, weights=gains)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(1000):
        ids = rng.integers(len(counts), size=len(counts))
        deltas.append(totals[ids].sum() / counts[ids].sum())
    return np.quantile(deltas, [0.025, 0.975])


def evaluate(model, history, q, truth, folder):
    # По умолчанию у пустой выдачи все метрики равны нулю.
    values = np.zeros((q.height, 4))
    hits = np.zeros(q.height, dtype=int)
    past = history.filter(pl.col(T) < CUT)
    for frame in tr.blocks(past, q, CUT, folder):
        prob = model.predict_proba(frame.select(tr.FEATURES).to_numpy(order="c"), thread_count=3)[:, 1]
        grouped = (frame.with_columns(pl.Series("prob", prob))
                   .group_by(Q).agg(
                       pl.col(I).sort_by("position").alias("base"),
                       pl.col(I).sort_by(["prob", "position"], descending=[True, False]).alias("cat"),
                       pl.col(I).filter(pl.col("personal_score") >= 0).alias("own")))
        for req, base, cat, own in grouped.iter_rows():
            target = truth[req]
            watched = set(own)
            # Третий вариант сохраняет личный список, а остальные позиции отдаёт модели.
            mix = [i for i in base if i in watched] + [i for i in cat if i not in watched]
            ndcg, recall = v.metric(base, target)
            values[req] = ndcg, v.metric(cat, target)[0], v.metric(mix, target)[0], recall
            hits[req] = 2 if ndcg > 0 else int(recall > 0)
    print("Сравнение на новых запросах")
    users = q.sort(Q)[U].to_numpy()
    means = values.mean(axis=0)
    print(f"Каскад                 NDCG@10 = {means[0]:.6f}")
    for col, name in [(1, "CatBoost"), (2, "Личные + CatBoost")]:
        delta = values[:, col] - values[:, 0]
        low, high = buyer_interval(users, delta)
        print(f"{name:<22} NDCG@10 = {means[col]:.6f}  разница {delta.mean():+.6f}")
        print(f"  95% интервал разницы с каскадом [{low:+.6f}, {high:+.6f}]")
    print(f"Общий Recall@100 = {means[3]:.6f}")
    print(f"Каскад, первое попадание | места с 1 по 10 = {(hits==2).sum():,} | места с 11 по 100 = {(hits==1).sum():,}"
          f" | нет попаданий в сотне = {(hits==0).sum():,}")
    return values


def main(root=ROOT):
    folder = root / "artifacts"
    model = tr.CatBoostClassifier().load_model(str(folder / "ranker_experiment.cbm"))
    p.check(model.feature_names_ == tr.FEATURES, "Нужна модель из train_ranker.py")
    old = pl.read_parquet(folder / "val_requests.parquet", columns=[U, A])
    history = pl.scan_parquet(root / "data" / "history.parquet")
    print("Подготовка новых запросов за тот же контрольный день...", flush=True)
    q, truth = new_queries(history, old)
    print(f"Новых запросов {q.height:,} | покупателей {q[U].n_unique():,}"
          f" | пар с сообщениями {sum(map(len, truth.values())):,}", flush=True)
    evaluate(model, history, q, truth, folder)


if __name__ == "__main__":
    main()
