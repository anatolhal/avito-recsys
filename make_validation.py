"""Восстановление исходной контрольной выборки по номерам строк в списке пар."""
from pathlib import Path
import predict as p
from predict import pl, U, A, I, G, T, Q, KEY

ROOT = Path(__file__).resolve().parent
AT = "anchor_view_offset_us"
CUT = -p.DAY


def anchors(history):
    # Нумерация с нуля после сортировки по подписанным идентификаторам.
    return (history.filter((pl.col("event_type") == "view") &
                           pl.col(T).is_between(CUT - p.DAY // 4, CUT, closed="left"))
            .select(U, pl.col(I).alias(A), pl.col(T).alias(AT), *G)
            .sort([U, A, AT, *G]).unique(subset=[U, A], keep="last")
            .sort([U, A]).collect(engine="streaming").with_row_index("idx"))


def main(root=ROOT):
    from check_holdout import future_targets
    history = pl.scan_parquet(root / "data" / "history.parquet")
    all_views = anchors(history)
    indices = root / "validation_rows.txt"
    if indices.exists():
        rows = [int(x) for x in indices.read_text(encoding="utf-8").splitlines()]
        p.check(len(set(rows)) == len(rows) and min(rows) >= 0 and max(rows) < all_views.height,
                "Индексы не соответствуют истории")
        views = all_views[rows]
    else:
        views = all_views.sample(n=min(20000, all_views.height), seed=42)
        print("Новая выборка с seed=42. Числа могут отличаться от исходного эксперимента.")
    q = views.drop("idx").with_columns(pl.concat_str(
        pl.lit("v"), pl.col(U), pl.col(A), separator="_").alias(Q))
    # Из следующего дня берём только метки. Ни одно будущее событие не входит в признаки.
    labels = (q.join(future_targets(history), on=KEY).select(Q, A, pl.col("targets").alias(I))
              .explode(I, empty_as_null=False).filter(pl.col(I) != pl.col(A))
              .select(Q, I).unique().sort([Q, I]))
    q = q.rename({g:"anchor_" + g for g in G})
    folder = root / "artifacts"
    folder.mkdir(exist_ok=True)
    q.write_parquet(folder / "val_requests.parquet")
    labels.write_parquet(folder / "val_labels.parquet")
    print(f"Запросов {q.height:,} | с ответами {labels[Q].n_unique():,} | пар {labels.height:,}")


if __name__ == "__main__":
    main()
