"""kiloarc-check and the reference outputs it compares with."""
import hashlib
import json
from pathlib import Path

import pytest

import cli

REFERENCES = json.loads((Path(__file__).resolve().parents[1] / "smoke-speed.json").read_text())


def test_every_reference_is_complete_and_distinct():
    entries = REFERENCES["references"]
    assert REFERENCES["prompt_ids"] == [9707, 11, 1879, 30] and REFERENCES["tokens"] == 65
    assert entries[0]["weights"] == cli.DEFAULT_WEIGHTS
    assert len({e["index_sha256"] for e in entries}) == len(entries)
    assert all(len(e["ids"]) == 65 and len(e["index_sha256"]) == 64 for e in entries)


class FakeEngine:
    def __init__(self, ids):
        self.ids, self.argv = ids, None

    def main(self, argv):
        self.argv = argv
        print("log line")
        print(json.dumps({"ids": self.ids, "decode_tokens_s": 137.0, "prefill_s": 0.0187}))


def weights_dir(tmp_path, index):
    (tmp_path / "model.safetensors.index.json").write_bytes(index)
    return str(tmp_path)


def known_index(monkeypatch, tmp_path):
    """A folder whose index hash is registered as the first reference."""
    index = b'{"weight_map": {}}'
    digest = hashlib.sha256(index).hexdigest()
    first = {**REFERENCES["references"][0], "index_sha256": digest}
    monkeypatch.setattr(cli, "_references", lambda: {**REFERENCES, "references": [first]})
    return weights_dir(tmp_path, index), first["ids"]


def test_pass(monkeypatch, tmp_path, capsys):
    folder, ids = known_index(monkeypatch, tmp_path)
    engine = FakeEngine(ids)
    monkeypatch.setattr(cli, "_engine", lambda: engine)
    cli.check([folder, "lib.so"])
    assert engine.argv[:2] == [folder, "lib.so"] and engine.argv[engine.argv.index("--tokens") + 1] == "65"
    out = capsys.readouterr().out
    assert out.startswith("PASS: 65 tokens match the reference") and "137.0 token/s" in out


def test_fail_names_the_first_different_token(monkeypatch, tmp_path):
    folder, ids = known_index(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_engine", lambda: FakeEngine(ids[:10] + [0] + ids[11:]))
    with pytest.raises(SystemExit, match="at token 10"):
        cli.check([folder])


def test_unknown_weights_report_speed_only(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_engine", lambda: FakeEngine([1, 2, 3]))
    cli.check([weights_dir(tmp_path, b"{}")])
    assert capsys.readouterr().out.startswith("NOTE: no reference output for these weights")


@pytest.mark.parametrize("argv", [[], ["a", "b", "c"], ["--help"]])
def test_usage(argv):
    with pytest.raises(SystemExit, match="usage: kiloarc-check"):
        cli.check(argv)
