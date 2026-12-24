"""Which tests run, and where.

``--changed-since COMMIT`` runs only those that the changes can affect. With ``-n``,
all tests of a model run in the same process, so that it loads its tokenizer once.
"""

import pytest

from tests.selection import affected_tests, changed_files, model_of


def pytest_addoption(parser):
    parser.addoption(
        "--changed-since",
        metavar="COMMIT",
        help="only run the tests that the changes since COMMIT can affect",
    )


def pytest_collection_modifyitems(config, items):
    if commit := config.getoption("--changed-since"):
        kept = affected_tests(items, changed_files(commit))
        config.hook.pytest_deselected(items=set(items) - set(kept))
        items[:] = kept
    for item in items:
        item.add_marker(pytest.mark.xdist_group(model_of(item) or item.path.stem))
