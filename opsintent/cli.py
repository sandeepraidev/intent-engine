"""Unified command-line interface: ``opsintent <command>``."""

from __future__ import annotations

import argparse
import json
import logging

from opsintent.settings import get_settings


def _cmd_gen_data(args: argparse.Namespace) -> None:
    from opsintent.data.clean import clean_file
    from opsintent.data.generator import write_dataset

    write_dataset()
    clean_file()


def _cmd_train(args: argparse.Namespace) -> None:
    from opsintent.pipeline.train import train

    train(strategy=args.strategy, regenerate=args.regenerate)


def _cmd_eval(args: argparse.Namespace) -> None:
    from opsintent.pipeline.evaluate import write_report

    path = write_report(strategies=args.strategies)
    print(f"Report written to {path}")


def _cmd_classify(args: argparse.Namespace) -> None:
    from opsintent.api.deps import build_service

    service = build_service()
    result = service.classify(args.query)
    print(json.dumps(result.model_dump(mode="json"), indent=2))


def _cmd_serve(args: argparse.Namespace) -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("opsintent.api.app:app", host=args.host, port=args.port, reload=args.reload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opsintent", description="OpsIntent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("gen-data", help="Generate + clean the synthetic dataset.").set_defaults(
        func=_cmd_gen_data
    )

    p_train = sub.add_parser("train", help="Train and persist a classifier.")
    p_train.add_argument("--strategy", default=None)
    p_train.add_argument("--regenerate", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Benchmark strategies and write the report.")
    p_eval.add_argument("--strategies", nargs="*", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    p_cls = sub.add_parser("classify", help="Classify a single query.")
    p_cls.add_argument("query")
    p_cls.set_defaults(func=_cmd_classify)

    p_serve = sub.add_parser("serve", help="Run the FastAPI server.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main() -> None:
    logging.basicConfig(level=get_settings().log_level)
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
