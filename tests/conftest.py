import pytest

from lens.config import Settings
from lens.engine import Engine
from lens.model import LensModel

IOI_PROMPT = "When Mary and John went to the store, John gave a drink to"


@pytest.fixture(scope="session")
def settings():
    return Settings.from_env()


@pytest.fixture(scope="session")
def model(settings):
    return LensModel(settings.model_name, settings.device)


@pytest.fixture(scope="session")
def engine(model, settings):
    return Engine(model, settings.max_tokens)


@pytest.fixture(scope="session")
def run(engine):
    return engine.run(IOI_PROMPT)
