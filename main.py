"""Entry point.

    python main.py                      interactive menu
    python main.py screen --capital 10000
    python main.py backtest --years 2 --fundamentals results/screen_YYYY-MM-DD.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import config

DEFAULT_OUTPUT = Path("results")


def ask_float(prompt: str, default: float | None = None, lo: float = 0.0, hi: float | None = None) -> float:
    while True:
        raw = input(prompt).strip().replace(",", ".")
        if not raw and default is not None:
            return default
        try:
            val = float(raw)
        except ValueError:
            print("  Please enter a number.")
            continue
        if val < lo or (hi is not None and val > hi):
            print(f"  Value must be between {lo} and {hi if hi is not None else 'inf'}.")
            continue
        return val


def cmd_screen(args) -> None:
    from screener import report, screen

    report.banner()
    capital = args.capital if args.capital is not None else ask_float("Total capital (USD): ", lo=1)
    if args.interactive:
        args.max_weight = ask_float(f"Max weight per stock % [{config.DEFAULT_MAX_WEIGHT_PCT:g}]: ",
                                    config.DEFAULT_MAX_WEIGHT_PCT, 1, 100)
        args.cash_reserve = ask_float(f"Cash reserve % [{config.DEFAULT_CASH_RESERVE_PCT:g}]: ",
                                      config.DEFAULT_CASH_RESERVE_PCT, 0, 99)
        args.no_staged = input("Staged entry over 4 weeks? (Y/n): ").strip().lower() == "n"

    t0 = time.time()
    print("\nScanning S&P 500 (this takes a few minutes)...\n")
    res = screen.run_screen(capital, args.max_weight, args.cash_reserve,
                            progress=report.progress_line, cache_dir=args.output)
    report.print_result(res, capital, args.cash_reserve, 1 if args.no_staged else config.STAGED_ENTRY_WEEKS)
    if not res.candidates.empty:
        cand, pos = report.save_csv(res, args.output)
        print(f"\nSaved: {cand}\n       {pos}")
    print(f"Done in {time.time() - t0:.0f}s.")


def cmd_backtest(args) -> None:
    from screener import study

    fundamentals = args.fundamentals
    if fundamentals is None:
        latest = sorted(Path(args.output).glob("screen_*.csv"))
        fundamentals = latest[-1] if latest else None
    if fundamentals:
        print(f"Using fundamentals from {fundamentals} for the hybrid (biased) variant.")
    else:
        print("No screen CSV found: running technical-only variants. Run `screen` first for the hybrid variant.")

    t0 = time.time()
    table, _ = study.run_study(args.years, Path(args.output), fundamentals, args.top)
    print("\n" + table.to_string(index=False))
    print(f"\nSaved results to {Path(args.output).resolve()} ({time.time() - t0:.0f}s)")


def menu() -> None:
    while True:
        print("\n[1] Run screen   [2] Run 5-year backtest   [3] Run 2-year backtest   [4] Quit")
        choice = input("> ").strip()
        if choice == "1":
            cmd_screen(argparse.Namespace(capital=None, max_weight=config.DEFAULT_MAX_WEIGHT_PCT,
                                          cash_reserve=config.DEFAULT_CASH_RESERVE_PCT, no_staged=False,
                                          output=DEFAULT_OUTPUT, interactive=True))
        elif choice in ("2", "3"):
            years = 5 if choice == "2" else 2
            cmd_backtest(argparse.Namespace(years=years, fundamentals=None,
                                            top=config.MAX_POSITIONS, output=DEFAULT_OUTPUT))
        elif choice == "4":
            return
        else:
            print("Invalid choice.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="S&P 500 hybrid stock screener and backtester")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("screen", help="scan the S&P 500 and build a portfolio")
    s.add_argument("--capital", type=float, help="total capital in USD (prompted if omitted)")
    s.add_argument("--max-weight", type=float, default=config.DEFAULT_MAX_WEIGHT_PCT, help="max %% per stock")
    s.add_argument("--cash-reserve", type=float, default=config.DEFAULT_CASH_RESERVE_PCT, help="cash reserve %%")
    s.add_argument("--no-staged", action="store_true", help="disable the staged-entry plan")
    s.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    s.set_defaults(func=cmd_screen, interactive=False)

    b = sub.add_parser("backtest", help="backtest the strategy over past years")
    b.add_argument("--years", type=int, default=config.BACKTEST_YEARS)
    b.add_argument("--top", type=int, default=config.MAX_POSITIONS, help="number of holdings")
    b.add_argument("--fundamentals", type=Path, help="screen CSV for the hybrid variant (default: latest)")
    b.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    b.set_defaults(func=cmd_backtest)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    try:
        if args.command is None:
            menu()
        else:
            args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
