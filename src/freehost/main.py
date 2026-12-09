import argparse
import logging

import uvicorn

from .colab import ColabCLI
from .config import Settings


def run() -> None:
    parser = argparse.ArgumentParser(prog="freehost", description="Local-first remote GPU backend")
    subcommands = parser.add_subparsers(dest="command")
    serve = subcommands.add_parser("serve", help="start the local OpenAI-compatible API")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    subcommands.add_parser("down", help="stop the managed Colab session")
    subcommands.add_parser("status", help="show Colab session status")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = Settings.from_env()

    if args.command == "down":
        stopped = ColabCLI(settings.colab_bin).stop(settings.colab_session)
        print(
            f"Stopped Colab session '{settings.colab_session}'."
            if stopped
            else f"No Colab session '{settings.colab_session}' was running."
        )
        return

    if args.command == "status":
        cli = ColabCLI(settings.colab_bin)
        session = cli.session(settings.colab_session)
        if session is None:
            print(f"No Colab session '{settings.colab_session}'.")
            return
        result = cli.exec_shell(
            settings.colab_session,
            "echo FREEHOST_HW_BEGIN; nvidia-smi --query-gpu=name,memory.total,memory.used "
            "--format=csv,noheader,nounits 2>/dev/null || echo NO_GPU; "
            "echo FREEHOST_HW_END",
        )
        print(result.stdout.strip())
        return

    if settings.runtime not in {"mock", "colab"}:
        raise SystemExit(
            f"Runtime '{settings.runtime}' is not implemented. Use mock or colab."
        )
    if args.host is not None or args.port is not None:
        settings = Settings(
            **{
                **settings.__dict__,
                "host": args.host or settings.host,
                "port": args.port or settings.port,
            }
        )
    if settings.host != "127.0.0.1" and settings.host != "localhost":
        logging.getLogger("freehost").warning(
            "Binding FreeHost outside loopback without an API key; do not expose it."
        )
    uvicorn.run(
        "freehost.api:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        access_log=True,
    )


if __name__ == "__main__":
    run()
