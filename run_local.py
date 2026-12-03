"""Run the research agent locally.

Examples::

    python run_local.py "graph neural networks for time series" --max-results 5
    python run_local.py --serve --port 8000
"""

import sys

from agent.local_runner import main

if __name__ == "__main__":
    sys.exit(main())
