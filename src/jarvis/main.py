from __future__ import annotations

import sys

from .cli.terminal import main


def entrypoint() -> None:
    main()


if __name__ == "__main__":
    entrypoint()
