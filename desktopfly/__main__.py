"""DesktopFly Linux — fruit fly driven by the FlyWire connectome."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--simtest" in argv:
        from .tests import run_simtest
        return run_simtest()
    if "--behaviortest" in argv:
        from .tests import run_behavior_test
        return run_behavior_test()
    if "--demo-gif" in argv:
        from .demo import run_demo_gif
        return run_demo_gif()
    overlay = "--window" not in argv
    from .instance import ensure_single_instance
    ensure_single_instance()
    from .app import run_app
    return run_app(overlay=overlay)


if __name__ == "__main__":
    raise SystemExit(main())
