from pathlib import Path
import sys

import pytest
import yaml

NDP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NDP_DIR))


@pytest.fixture(params=sorted(NDP_DIR.glob('*.yaml')), ids=lambda path: path.stem)
def config(request):
    """Validate every shipped top-level experiment, with a fresh config per test."""
    return yaml.safe_load(request.param.read_text())
