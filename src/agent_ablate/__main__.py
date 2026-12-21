"""Allow ``python -m agent_ablate ...`` as well as the ``agent-ablate`` entry point."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
