"""Запуск рядом с predict.py и validate.py. Файлы ответов не меняются."""
from math import log1p
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import validate as v
from validate import A, G, I, KEY, Q, T, U, p, pl

# Через сколько часов при прочих равных оценка объявления уменьшится вдвое.
HOURS = (6, 1)


def personal_signals(week, q):
    # Берём только прошлое покупателей из проверяемых запросов.
    own = (week.join(q.select(KEY).unique(), on=KEY, how="semi")
           .group_by(*KEY, I)
           .agg(pl.col(T).max(), (~pl.col("fav")).sum().alias("views"), pl.col("fav").any())
           .select(*KEY, I, T, "views", "fav"))
    result = {}
    for u, m, r, item, last, views, favorite in own.iter_rows():
        interest = 1 + log1p(views) + 3 * favorite
        age_hours = -last * 24 / p.DAY
        result.setdefault((u, m, r), {})[item] = (interest, age_hours)
    return result


def reorder(ids, signals, hours):
    # Меняем только порядок личных рекомендаций. Остальные оставляем на своих местах.
    def key(item):
        interest, age = signals[item]
        return (-interest / (1 + age / hours), item)

    ranked = iter(sorted((i for i in ids if i in signals), key=key))
    return [next(ranked) if i in signals else i for i in ids]


def main(root=Path(__file__).resolve().parent):
    folder = root / "artifacts"
    labels = pl.read_parquet(folder / "val_labels.parquet").select(Q, I).unique()
    truth = {req: set(ids) for req, ids in labels.group_by(Q).agg(I).iter_rows()}
    # Повторяем выбор запросов для метрик из validate.py.
    q = (pl.read_parquet(folder / "val_requests.parquet")
         .rename({"anchor_microcat_id": G[0], "anchor_region_id": G[1]})
         .join(labels, on=Q, how="semi")
         .with_columns((pl.struct(G).hash(seed=42) % p.BLOCKS).alias("block")))
    p.check(q.height == q[Q].n_unique() == len(truth) > 0, "Проверь файлы валидации")
    p.check(q["anchor_view_offset_us"].is_between(
        v.CUTOFF - p.DAY // 4, v.CUTOFF, closed="left").fill_null(False).all(),
        "Не совпадает время запросов")
    schema = {U: q.schema[U], I: q.schema[A], **{g: q.schema[g] for g in G},
              T: pl.Int64, "fav": pl.Boolean}
    scores = []
    print(f"Запросов с известными ответами = {len(truth)}", flush=True)
    with TemporaryDirectory(dir=folder) as temp:
        history = pl.scan_parquet(root / "data" / "history.parquet")
        contacts = v.prepare(history, q, Path(temp))
        for block in sorted(q["block"].unique()):
            part = q.filter(pl.col("block") == block)
            week = p.read_block(Path(temp), block, schema)
            signals = personal_signals(week, part)
            keys = {req: key for req, *key in part.select(Q, *KEY).iter_rows()}
            for req, _, ids in v.candidates(part, week, contacts):
                own = signals.get(tuple(keys[req]), {})
                # Сначала строим все списки, только затем сверяем с будущими сообщениями.
                variants = [ids] + [reorder(ids, own, h) for h in HOURS]
                target = truth[req]
                ndcg = [v.metric(items, target)[0] for items in variants]
                recall = v.metric(ids, target)[1]
                late_hit = not target.intersection(ids[:10]) and recall > 0
                scores.append((*ndcg, recall, late_hit))
            del week, signals
    p.check(len(scores) == len(truth), "Потеряны запросы")
    base = mean(row[0] for row in scores)
    print(f"Было (24 ч)   NDCG@10 = {base:.6f}")
    for col, h in enumerate(HOURS, 1):
        value = mean(row[col] for row in scores)
        print(f"Вариант {h} ч   NDCG@10 = {value:.6f}  разница {value-base:+.6f}")
    print(f"Recall@100 для всех вариантов = {mean(row[-2] for row in scores):.6f}")
    print(f"Запросов с первым попаданием в исходном списке на позициях с 11 по 100 = {sum(row[-1] for row in scores)}")


if __name__ == "__main__":
    main()
