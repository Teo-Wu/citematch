"""The old `--out` flag and its alias `--out-dir` parse alike in these tools."""

import pytest
from cli_alias import check_alias


@pytest.mark.parametrize(
    "name",
    [
        "dataset/BuildSilverSet",
        "dataset/FabricateAbsent",
        "dataset/FetchTypeSample",
        "dataset/FitStringProfiles",
    ],
)
def test_out_dir_is_alias_of_out(name: str) -> None:
    check_alias(name)
