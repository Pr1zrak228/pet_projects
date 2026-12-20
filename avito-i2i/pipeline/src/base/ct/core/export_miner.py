"""Export the early CatBoost teacher for in-process top-100 mining."""

import argparse
from pathlib import Path

from catboost import CatBoostClassifier

parser = argparse.ArgumentParser()
parser.add_argument("output")
parser.add_argument("--teacher", type=Path, default=Path(__file__).parent / "frozen/teacher.cbm")
args = parser.parse_args()
teacher = CatBoostClassifier().load_model(str(args.teacher))
assert len(teacher.feature_names_) == 205
teacher.save_model(args.output, format="cpp")
