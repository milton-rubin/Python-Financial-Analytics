"""Command line risk report:  python -m finanalytics prices.csv"""

import argparse

import pandas as pd

from . import data, performance, risk


def build_report(prices, level=0.99):
    clean, quality = data.clean_prices(prices)
    r = performance.returns(clean)
    stats = pd.DataFrame({c: performance.summary(r[c]) for c in r})
    tails = pd.DataFrame(
        {c: dict(zip(("var", "es"), risk.var_es(r[c], level))) for c in r})
    return quality, pd.concat([stats, tails])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Risk and performance report from a price CSV.")
    parser.add_argument("csv", help="file with a 'date' column and one price column per asset")
    parser.add_argument("--level", type=float, default=0.99)
    parser.add_argument("--out", help="optional CSV for the results")
    args = parser.parse_args(argv)
    quality, table = build_report(data.load_csv(args.csv), args.level)
    print("Data quality:", quality)
    print(table.round(4).to_string())
    if args.out:
        table.to_csv(args.out)


if __name__ == "__main__":
    main()
