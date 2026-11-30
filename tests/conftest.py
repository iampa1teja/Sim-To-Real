"""Test-runner anchor (contracts §13, §14 decision 20).

Its presence makes pytest (default "prepend" import mode) put ``tests/`` on ``sys.path``, so test files can
``import support``. It also puts every ``tests/core/<topic>`` folder on ``sys.path`` so the shared helper test
modules (``test_generation_support``, ``test_datasets_support``) import by basename from any topic folder.
It defines no fixtures, hooks or markers; tests are ``unittest.TestCase`` classes.
"""

import sys
from pathlib import Path

for _topic in sorted((Path(__file__).resolve().parent / "core").iterdir()):
    if _topic.is_dir() and not _topic.name.startswith(("_", ".")) and str(_topic) not in sys.path:
        sys.path.append(str(_topic))
