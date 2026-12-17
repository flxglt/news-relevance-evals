from __future__ import annotations

import io
from pathlib import Path
from typing import Any, cast

import pytest
from botocore.exceptions import ClientError

from newsrel.storage import LocalStore, S3Store, Store


def exercise(store: Store) -> None:
    assert not store.exists("runs/a/x.jsonl")
    rows = [{"b": 2, "a": "é"}, {"n": None}]
    store.write_jsonl("runs/a/x.jsonl", rows)
    assert store.exists("runs/a/x.jsonl")
    assert store.read_jsonl("runs/a/x.jsonl") == rows
    store.write_json("runs/a/m.json", {"k": [1, 2], "z": "ü"})
    assert store.read_json("runs/a/m.json") == {"k": [1, 2], "z": "ü"}


def test_local_store_roundtrip(tmp_path: Path) -> None:
    exercise(LocalStore(tmp_path))


def test_local_store_overwrite_is_atomic_and_leaves_no_temp_files(tmp_path: Path) -> None:
    s = LocalStore(tmp_path)
    s.write_jsonl("k/x.jsonl", [{"v": 1}])
    s.write_jsonl("k/x.jsonl", [{"v": 2}])
    assert s.read_jsonl("k/x.jsonl") == [{"v": 2}]
    assert [p.name for p in (tmp_path / "k").iterdir()] == ["x.jsonl"]


def test_local_store_failed_write_keeps_old_content(tmp_path: Path) -> None:
    s = LocalStore(tmp_path)
    s.write_jsonl("k/x.jsonl", [{"v": 1}])

    def boom() -> Any:
        yield {"v": 2}
        raise RuntimeError("mid-write failure")

    with pytest.raises(RuntimeError):
        s.write_jsonl("k/x.jsonl", boom())
    assert s.read_jsonl("k/x.jsonl") == [{"v": 1}]
    assert [p.name for p in (tmp_path / "k").iterdir()] == ["x.jsonl"]


def test_local_store_rejects_keys_escaping_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        LocalStore(tmp_path / "root").exists("../outside")


class FakeS3:
    """Just enough of the S3 client for S3Store."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> dict[str, Any]:  # noqa: N803
        self.objects[(Bucket, Key)] = Body
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        return {}


def test_s3_store_roundtrip_with_prefix() -> None:
    fake = FakeS3()
    store = S3Store("bucket", "pre/fix/", client=cast("Any", fake))
    exercise(store)
    assert ("bucket", "pre/fix/runs/a/x.jsonl") in fake.objects


def test_s3_store_propagates_non_404_errors() -> None:
    class Denied(FakeS3):
        def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
            raise ClientError({"Error": {"Code": "403", "Message": "Denied"}}, "HeadObject")

    store = S3Store("bucket", client=cast("Any", Denied()))
    with pytest.raises(ClientError):
        store.exists("x")
