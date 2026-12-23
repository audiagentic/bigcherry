"""KSR09 declaration coverage without opening containers or GPU devices."""
import pytest
import yaml

from bigcherry.core.paths import REPO_ROOT
from bigcherry.engine_adapters.radiance_kernel_reach import declaration_digest, layouts

CONFIGS = REPO_ROOT / "engines/radiance/configs"


def test_all_ranks_and_candidates():
    inputs = layouts(CONFIGS)
    assert {x.path for x in inputs} == set(CONFIGS.rglob("*.yaml"))
    assert {x.source for x in inputs} == {"shipped", "candidate"}
    for x in inputs:
        assert sorted(i for card in set(x.ranks) for i in x.ranks_for(card)) == list(range(len(x.ranks)))


def test_rank_order_helpers_and_digest(tmp_path):
    data = {"models": {"a": {"model": "a.rad", "tp": 3}}, "server": {"kernels": "a,b"},
            "x-bigcherry": {"ranks": [{"arch": "a", "count": 2}, {"arch": "b", "count": 1}],
                            "helpers": [{"arch": "a", "count": "all"}]}}
    path = tmp_path / "a.yaml"
    path.write_text(yaml.safe_dump(data))
    original = layouts(tmp_path)
    assert original[0].ranks_for("a") == (0, 1)
    assert original[0].ranks_for("b") == (2,)
    assert original[0].helpers_for("a") == ({"arch": "a", "count": "all"},)
    assert not original[0].helpers_for("b")
    digest = declaration_digest(original)
    data["server"]["port"] = 8080
    path.write_text(yaml.safe_dump(data))
    assert declaration_digest(layouts(tmp_path, [path])) == digest
    data["server"]["kernels"] = "b,a"
    path.write_text(yaml.safe_dump(data))
    assert declaration_digest(layouts(tmp_path)) != digest
    data["models"]["a"]["tp"] = 2
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="rank count"):
        layouts(tmp_path)
