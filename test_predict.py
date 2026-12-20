"""Проверка на искусственных данных без доступа к исходным Parquet."""

import tempfile
from pathlib import Path
import unittest

import predict as p
import polars as pl


class CascadeTest(unittest.TestCase):
    def test_priority(self):
        self.assertEqual(p.cascade(1, [1, 5, 6], [3, 5, 7], {3}), [5, 6, 7])
        self.assertEqual(p.cascade(1, [], range(30), set()), [0] + list(range(2, 11)))

    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Учитываем избранное покупателя 7. Исключаем объявление 3, по которому он уже писал.
            events = [
                (7, 1, "view", -2, 4, 5),
                (7, -2, "favorite", -9, 4, 5),
                (7, 3, "view", -8, 4, 5),
                (7, 3, "first_text_message", -20 * p.DAY, 4, 5),
                (8, 1, "view", -4, 4, 5),
                (8, 4, "view", -3, 4, 5),
                (8, 5, "view", -5, 4, 5),
                (8, 6, "view", -5, 4, 5),
                (8, 7, "view", -5, 4, 5),
                (8, 8, "view", 0, 4, 5),
                (9, 10, "view", -1, 4, 9),
                (11, 12, "view", -2, 4, 5),
                (8, 4, "view", -15, 4, 5),
                (7, -2, "first_text_message", 1, 4, 5),
            ]
            cat = [
                (1, 4, 5),
                (-2, 4, 5),
                (3, 4, 5),
                (4, 4, 5),
                (5, 4, 7),
                (6, 3, 5),
                (8, 4, 5),
                (12, 4, 5),
            ]
            req = [("r_9_10", 9, 10, -1), ("r_7_1", 7, 1, -2)]
            pl.DataFrame(
                events, schema=[p.U, p.I, "event_type", p.T, *p.G], orient="row"
            ).write_parquet(root / "history.parquet")
            pl.DataFrame(cat, schema=[p.I, *p.G], orient="row").write_parquet(
                root / "catalog.parquet"
            )
            q = pl.DataFrame(req, schema=[p.Q, p.U, p.A, "anchor_view_offset_us"], orient="row")
            q.write_parquet(root / "requests_extra.parquet")
            q.tail(1).write_parquet(root / "requests.parquet")
            p.run(root, root)
            self.assertEqual((root / "answer.csv").read_text(), "request_id,item_ids\nr_7_1,-2 4\n")
            df = pl.read_csv(root / "answer_extra.csv", empty_string_is_null=False)
            self.assertEqual(df.rows(), [("r_9_10", ""), ("r_7_1", "-2 4")])
            p.run(root, root, fill=True)
            self.assertEqual(pl.read_csv(root / "answer.csv")["item_ids"][0], "-2 4 12")


if __name__ == "__main__":
    unittest.main()
