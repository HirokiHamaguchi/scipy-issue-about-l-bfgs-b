"""Run from cutest-benchmark with the activated SciPy development environment."""
import argparse
import fcntl

from src import common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="check builds and prepare CUTEst problems")
    prep.add_argument("--clean", action="store_true", help="delete benchmark/ and results/ first")
    cut = sub.add_parser("cutest", help="resume CUTEst solves")
    cut.add_argument("names", nargs="*", help="default: all prepared problems")
    cut.add_argument("--overwrite", action="store_true", help="replace selected problems")
    cut.add_argument("--repeats", type=int, help="solves per setting (default: saved count or 1)")
    sub.add_parser("quadratics", help="time two fixed-iteration workloads")
    sub.add_parser("validate", help="run numerical checks")
    sub.add_parser("analyze", help="render results from JSON only")
    args = parser.parse_args()

    if args.command == "analyze":
        from src import analyze
        analyze.main()
    elif args.command == "prepare":
        from src import prepare
        prepare.main(args.clean)
    else:
        common.check_environment()
        if args.command == "cutest":
            from src import cutest
            if args.repeats is not None and args.repeats < 1:
                parser.error("--repeats must be positive")
            cutest.main(args.names, args.overwrite, args.repeats)
        elif args.command == "quadratics":
            from src import quadratics
            quadratics.main()
        else:
            from src import validate
            validate.main()


if __name__ == "__main__":
    with open(__file__) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
