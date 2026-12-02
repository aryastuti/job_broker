import pytest

from broker.db import connect


@pytest.fixture
def conn():
    return connect(":memory:")
