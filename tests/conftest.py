from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def resources() -> Path:
    return Path(__file__).parent / "resources"


@pytest.fixture(scope="session")
def mni_image(resources: Path) -> str:
    return str(resources / "MNI_test_ds5.nii.gz")


@pytest.fixture(scope="session")
def cube_image(resources: Path) -> str:
    return str(resources / "cube.nii.gz")


@pytest.fixture(scope="session")
def noisy_cube_image(resources: Path) -> str:
    return str(resources / "cube_noise.nii.gz")


@pytest.fixture(scope="session")
def cube_atlas(resources: Path) -> Path:
    return resources / "cube_atlas"
