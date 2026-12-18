"""`--challenge <folder>` runs the shared tests and that challenge's own, nothing else.

A test belongs to a challenge through its `folder` parameter or a
`@pytest.mark.challenge(<folder>, ...)` mark; a test with neither is shared.
"""

from pathlib import Path

import pytest

FOLDERS = {
    p.parent.name
    for p in (Path(__file__).parents[1] / "src" / "microduck_challenges").glob("*/challenge.toml")
}


def pytest_addoption(parser):
    parser.addoption(
        "--challenge",
        choices=sorted(FOLDERS),
        help="run only the shared tests and this challenge folder's own",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "challenge(*folders): the test only concerns these challenge folders"
    )


def pytest_collection_modifyitems(config, items):
    wanted = config.getoption("--challenge")
    if wanted is None:
        return
    keep, drop = [], []
    for item in items:
        owners = {f for mark in item.iter_markers("challenge") for f in mark.args}
        callspec = getattr(item, "callspec", None)
        if callspec is not None and "folder" in callspec.params:
            owners.add(callspec.params["folder"])
        (keep if not owners or wanted in owners else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
