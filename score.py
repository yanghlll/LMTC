import argparse
import json

import pandas as pd

from evaluation.benchmarks import BENCHMARKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--mmau-pro-test")
    parser.add_argument("--export")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    rows = {r["id"]: r for path in args.files for r in map(json.loads, open(path))}
    count = BENCHMARKS[args.benchmark]["count"]
    print(f"{args.benchmark}: {len(rows)}/{count} questions")
    if args.benchmark == "mmau_pro":
        table = pd.read_parquet(args.mmau_pro_test)
        table["model_output"] = [rows[str(i)]["text"] for i in table["id"]]
        table.to_parquet(args.export, index=False)
    else:
        print(f"accuracy {100 * sum(r['prediction'] == r['answer'] for r in rows.values()) / len(rows):.2f}")


if __name__ == "__main__":
    main()
