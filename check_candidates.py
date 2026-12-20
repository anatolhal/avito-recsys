"""Локальный эксперимент на запросах check_holdout.py. Не пишет ответы или модель."""
from pathlib import Path
from tempfile import TemporaryDirectory
import check_holdout as h
import predict_catboost as r
from check_holdout import pl, np, p, v, Q, U, A, I, T, AT, TYPE, KEY, G, CUT

ROOT = Path(__file__).resolve().parent
LOC = "location_id"
METHODS = ["Каскад", "Старая история", "Локация", "Просмотр → сообщение"]


def prepare(history, q, folder):
    # Отсекаем последний день до расчёта всех рекомендаций.
    past = history.filter(pl.col(T) < CUT).with_columns(pl.col(T) - CUT)
    groups = q.select(*G, "block").unique().lazy()
    actions = past.filter(pl.col(TYPE).is_in(["view", "favorite"])).select(
        U, I, *G, T, LOC, (pl.col(TYPE) == "favorite").alias("fav")).drop_nulls([U, I, *G, T])
    week = actions.filter(pl.col(T) >= -7 * p.DAY).join(groups, on=G, how="inner")
    p.split_table(week, folder)

    # Для старых событий достаточно истории покупателей из проверяемых запросов.
    older = (actions.filter(pl.col(T) < -7 * p.DAY)
             .join(q.select(KEY).unique().lazy(), on=KEY, how="semi")
             .group_by(*KEY, I).agg(pl.col(T).max(), pl.col("fav").any(),
                                    (~pl.col("fav")).sum().alias("views"))
             .collect(engine="streaming"))
    contacts = (past.filter(pl.col(TYPE) == "first_text_message").select(U, I, *G, T)
                .drop_nulls([U, I, T]).collect(engine="streaming"))
    return older, contacts


def older_lists(older, active, week, q, denied):
    # Сравниваем методы при одном и том же приближении активного каталога.
    # Возвращаем только забытые личные объявления с активностью за неделю.
    keys = [*KEY, I]
    age_score = (1 + pl.col("views").cast(pl.Float64).log1p() +
                 3 * pl.col("fav").cast(pl.Int32)) / (1 - pl.col(T) / p.DAY)
    recent = week.join(q.select(KEY).unique(), on=KEY, how="semi").select(keys).unique()
    return (older.join(q.select(KEY).unique(), on=KEY, how="semi")
            .join(active, on=[*G, I], how="semi").join(recent, on=keys, how="anti")
            .join(denied, on=[U, I], how="anti")
            .with_columns(age_score.alias("score")).sort(["score", I], descending=[True, False])
            .group_by(KEY).agg(pl.col(I).head(101).alias("older")))


def location_lists(q, week, active):
    # Место опоры берём именно из её просмотра. Пропуски не считаем совпадениями.
    anchor = (week.filter(~pl.col("fav")).select(U, *G, pl.col(I).alias(A),
              pl.col(T).alias(AT), LOC).join(q, on=[*KEY, A, AT], how="inner")
              .group_by(Q).agg(pl.col(LOC).drop_nulls().min()))
    # Для остальных объявлений берём последнюю известную локацию в группе.
    loc = (week.drop_nulls([LOC]).sort([T, LOC]).group_by(*G, I).agg(pl.col(LOC).last())
           .join(active, on=[*G, I], how="semi"))
    popular = (week.group_by(*G, I).agg(pl.col(U).n_unique().alias("buyers"))
               .join(loc, on=[*G, I]).join(q.join(anchor, on=Q).select(*G, LOC).unique(),
                                             on=[*G, LOC], how="semi")
               .sort(["buyers", I], descending=[True, False])
               .group_by(*G, LOC).agg(pl.col(I).head(100).alias("local")))
    return anchor, loc, popular


def contact_lists(q, week, messages, active):
    # Один голос за пару от каждого покупателя, который после просмотра опоры
    # впервые написал по другому объявлению в той же группе за 24 часа.
    links = (week.filter(~pl.col("fav")).select(*KEY, pl.col(I).alias(A), T)
             .join(q.select(A, *G).unique(), on=[A, *G], how="semi")
             .group_by(*KEY, A).agg(pl.col(T).max().alias("view_time")))
    messages = (messages.join(active, on=[*G, I], how="semi")
                .join(links.select(KEY).unique(), on=KEY, how="semi"))
    # Редкие пользователи с очень длинной историей могут сильно раздуть соединение.
    messages = (messages.sort([T, I], descending=[True, False])
                .group_by(KEY).head(30))
    return (links.join(messages, on=KEY)
            .filter((pl.col(A) != pl.col(I)) &
                    (pl.col(T) - pl.col("view_time")).is_between(1, p.DAY))
            .group_by(A, *G, I).agg(pl.col(U).n_unique().alias("votes"))
            .sort(["votes", I], descending=[True, False])
            .group_by(A, *G).agg(pl.col(I).head(100).alias("contacts")))


def variants(q, week, active, older, denied, messages):
    own, near, reserve = r.sources(q, week, active, denied)
    blocked = {u:set(ids) for u, ids in denied.group_by(U).agg(I).iter_rows()}
    old = older_lists(older, active, week, q, denied)
    anchor, loc, local = location_lists(q, week, active)
    actions = contact_lists(q, week, messages, active)
    joined = (q.join(own, on=KEY, how="left").join(near, on=[A, *G], how="left")
              .join(old, on=KEY, how="left").join(anchor, on=Q, how="left")
              .join(local, on=[*G, LOC], how="left").join(actions, on=[A, *G], how="left"))
    # Храним локации только для тех соседей, которые реально понадобятся.
    needed = near.select(*G, pl.col("similar").alias(I)).explode(I, empty_as_null=False)
    where = {(m, reg, i): place for m, reg, i, place in
             loc.join(needed, on=[*G, I], how="semi").select(*G, I, LOC).iter_rows()}
    for req, u, a, m, reg, place, prev, neighbors, earlier, nearby, leads in joined.select(
            Q, U, A, *G, LOC, "personal", "similar", "older", "local", "contacts").iter_rows():
        ban = blocked.get(u, ())
        popular = reserve.get((m, reg), ())
        first = v.extend([], prev, a, ban)

        def finish(*sources):
            ids = first
            for source in sources:
                ids = v.extend(ids, source, a, ban)
            return v.extend(ids, popular, a, ban)

        base = finish(neighbors)
        more = finish(earlier, neighbors)
        # Внутри соседей сначала идут совпадения локации. Регион остаётся обязательным.
        if place is None:
            geo = base
        else:
            local_first = sorted(neighbors or (), key=lambda i: where.get((m, reg, i)) != place)
            geo = finish(local_first, nearby)
        contact = finish(leads, neighbors)
        yield req, (base, more, geo, contact)


def compare(history, q, truth, folder):
    q = q.with_columns((pl.struct(G).hash(seed=42) % p.BLOCKS).alias("block"), pl.col(AT) - CUT)
    values = np.zeros((q.height, len(METHODS), 2))
    possible = np.zeros(q.height, dtype=bool)
    seen = set()
    with TemporaryDirectory(dir=folder, prefix="candidate_tmp_") as tmp:
        older, contacts = prepare(history, q, Path(tmp))
        recent = contacts.filter(pl.col(T) >= -7 * p.DAY).drop_nulls(G)
        denials = contacts.select(U, I).join(q.select(U).unique(), on=U, how="semi").unique()
        schema = {U:q.schema[U], I:q.schema[A], **{g:q.schema[g] for g in G},
                  T:pl.Int64, LOC:history.collect_schema()[LOC], "fav":pl.Boolean}
        blocks = sorted(q["block"].unique())
        for idx, number in enumerate(blocks, 1):
            part = q.filter(pl.col("block") == number)
            week = p.read_block(Path(tmp), number, schema)
            active = week.select(*G, I).unique()
            denied = denials.join(part.select(U).unique(), on=U, how="semi")
            messages = recent.join(part.select(G).unique(), on=G, how="semi")
            # Правильные ответы участвуют только в диагностике и расчёте метрик.
            for req, lists in variants(part, week, active, older, denied, messages):
                p.check(req not in seen, "Повтор запроса")
                seen.add(req)
                for j, ids in enumerate(lists):
                    p.check(len(ids) <= 100 and len(ids) == len(set(ids)), "Ошибка списка")
                    values[req, j] = v.metric(ids, truth[req])
            targets = pl.DataFrame([(req, i) for req in part[Q] for i in truth[req]],
                                   schema={Q:q.schema[Q], I:q.schema[A]}, orient="row")
            reachable = targets.join(part.select(Q, *G), on=Q).join(active, on=[*G, I], how="semi")
            possible[reachable[Q].to_numpy()] = True
            if idx % 8 == 0 or idx == len(blocks):
                print(f"Блок {idx}/{len(blocks)}", flush=True)
            del week, active
    p.check(len(seen) == q.height, "Потеряны запросы")
    print("Метод                   NDCG@10   Recall@100   Новые попадания / потери в первой сотне")
    miss = values[:, 0, 1] == 0
    users = q.sort(Q)[U].to_numpy()
    for j, name in enumerate(METHODS):
        ndcg, recall = values[:, j].mean(axis=0)
        hit = values[:, j, 1] > 0
        print(f"{name:<22}  {ndcg:.6f}  {recall:.6f}       {(miss & hit).sum()} / {(~miss & ~hit).sum()}")
        if j:
            delta = values[:, j, 0] - values[:, 0, 0]
            lo, hi = h.buyer_interval(users, delta)
            print(f"  Разница NDCG с каскадом {delta.mean():+.6f}, 95% интервал [{lo:+.6f}, {hi:+.6f}]")
    print(f"Без попаданий в сотне каскада: {miss.sum():,}")
    print(f"Из них нет ни одного правильного объявления с активностью за неделю: {(miss & ~possible).sum():,}")
    print(f"Есть в недельной истории группы, но каскад не нашёл: {(miss & possible).sum():,}")
    return values, possible


def main(root=ROOT):
    folder = root / "artifacts"
    history = pl.scan_parquet(root / "data" / "history.parquet")
    old = pl.read_parquet(folder / "val_requests.parquet", columns=[U, A])
    print("Восстанавливаем запросы расширенной проверки...", flush=True)
    q, truth = h.new_queries(history, old)
    print(f"Запросов {q.height:,} | покупателей {q[U].n_unique():,} | пар {sum(map(len, truth.values())):,}", flush=True)
    compare(history, q, truth, folder)


if __name__ == "__main__":
    main()
