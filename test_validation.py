"""Проверка расчёта метрик и временных границ на искусственных событиях."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import math
from make_validation import CUT, anchors, main
from validate import p, pl, Q, U, I, A, T, G, metric, candidates, prepare


class ValidationTest(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(metric([], {1}), (0, 0))
        self.assertEqual(metric(list(range(100)), {10}), (0, 1))
        self.assertEqual(metric(list(range(101)), {100}), (0, 0))
        self.assertAlmostEqual(metric([7, 5, 1], {1, 7})[0], 1.5 / (1 + 1 / math.log2(3)))

    def test_time(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            events = [
                (1, 11, 0, "view", 1, 1),                 # На границе просмотр уже недоступен
                (1, 10, -1, "view", 1, 1),
                (1, 10, -40, "view", 1, 1),
                (1, 12, -30, "favorite", 1, 1),
                (1, 13, -20, "favorite", 1, 1),
                (1, 13, -10 * p.DAY, "first_text_message", 1, 1),
                (1, 12, 0, "first_text_message", 1, 1),    # Попадает в проверочные ответы
                (1, 10, 2, "first_text_message", 1, 1),    # Исключаем опору
                (1, 13, 3, "first_text_message", 1, 1),    # Был контакт в прошлом
                (2, 14, -30, "favorite", 1, 2),
                (1, 14, 4, "first_text_message", 1, 2),    # Другой регион
                (1, 15, 5, "favorite", 1, 1),
                (1, 15, 6, "first_text_message", 1, 1),    # В прошлом объявление неизвестно
            ]
            df = pl.DataFrame(events, schema=[U, I, T, "event_type", *G], orient="row")
            df = df.with_columns(pl.col(T) + CUT)
            df.write_parquet(root / "data/history.parquet")
            self.assertEqual(anchors(df.lazy())["anchor_view_offset_us"].to_list(), [CUT-1])
            (root / "validation_rows.txt").write_text("0\n", encoding="utf-8")
            main(root)
            labels = pl.read_parquet(root / "artifacts/val_labels.parquet")
            self.assertEqual(labels.rows(), [("v_1_10", 12)])
            q = anchors(df.lazy()).with_columns(pl.lit(0).alias("block"), pl.lit("v_1_10").alias(Q))
            results = []
            for n, events in enumerate([df, df.filter(pl.col(T) < CUT)]):
                temp = root / str(n)
                contacts = prepare(events.lazy(), q, temp)
                week = p.read_block(temp, 0, {})
                results.append(list(candidates(q, week, contacts)))
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0], [("v_1_10", [12], [12])])


if __name__ == "__main__":
    unittest.main()
