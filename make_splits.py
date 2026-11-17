"""Train / validation / test split of the labelled photos, by group
(common.group_of) so that pages of one book or session are not on both sides.

The rule is kept in splits.json and the split is recomputed from it, so after
labelling new photos a rerun puts each one where its group belongs (new groups
go to train unless named with --val-groups).

Default: the last 3 phone photos of each phone session go to validation even
though the session is one group: they are the only real phone photos, and
validation without them would say nothing about the real use. Pages of the
same book can then be on both sides; read their numbers with that in mind.

Test: photos no training run looks at, not even to pick the best epoch, for
trying a finished model (evaluate.py --split test). Named with --test-groups
or --test-names (these win over validation), plus, with --test-frac F, each
remaining photo whose name hashes below F. The hash depends only on the name,
so a photo never changes side when photos are added, and the same photo is
test in every dataset that holds it with the same F.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from common import DEFAULT_DATASET, group_of


def name_hash(name):
    """A number in [0, 1) fixed by the name alone."""
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 16**8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--val-groups", nargs="*", default=None, help="whole groups that go to validation")
    ap.add_argument("--val-names", nargs="*", default=None, help="single photos that go to validation")
    ap.add_argument("--phone-val", type=int, default=None, help="last N photos of each phone session to validation")
    ap.add_argument("--test-groups", nargs="*", default=None, help="whole groups that go to test")
    ap.add_argument("--test-names", nargs="*", default=None, help="single photos that go to test")
    ap.add_argument("--test-frac", type=float, default=0.15,
                    help="about this fraction of the photos left after validation to test, by name hash")
    args = ap.parse_args()

    ds = Path(args.dataset)
    path = ds / "splits.json"
    old = json.loads(path.read_text())["rule"] if path.exists() else {}
    rule = {
        "val_groups": args.val_groups if args.val_groups is not None else old.get("val_groups", ["image_block_08"]),
        "val_names": args.val_names if args.val_names is not None else old.get("val_names", []),
        "phone_val": args.phone_val if args.phone_val is not None else old.get("phone_val", 3),
        "test_groups": args.test_groups if args.test_groups is not None else old.get("test_groups", []),
        "test_names": args.test_names if args.test_names is not None else old.get("test_names", []),
        "test_frac": args.test_frac if args.test_frac is not None else old.get("test_frac", 0.0),
    }

    names = sorted(pd.read_csv(ds / "index.csv")["name"])
    test = set(rule["test_names"]) | {n for n in names if group_of(n) in rule["test_groups"]}
    val = set(rule["val_names"])
    val |= {n for n in names if group_of(n) in rule["val_groups"]}
    phones = {}
    for n in names:
        if group_of(n).startswith("phone_"):
            phones.setdefault(group_of(n), []).append(n)
    for g in phones.values():
        val |= set(sorted(g)[-rule["phone_val"]:]) if rule["phone_val"] else set()
    val -= test
    test |= {n for n in names if n not in val and name_hash(n) < rule["test_frac"]}

    split = {"rule": rule,
             "train": [n for n in names if n not in val and n not in test],
             "val": [n for n in names if n in val],
             "test": [n for n in names if n in test]}
    path.write_text(json.dumps(split, indent=1))
    print(f"train {len(split['train'])}, val {len(split['val'])}: {split['val']}")
    print(f"test {len(split['test'])}: {split['test']}")


if __name__ == "__main__":
    main()
