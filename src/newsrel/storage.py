"""Key/value storage for pipeline artifacts: local filesystem or S3. Writes are atomic."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


class Store(Protocol):
    def exists(self, key: str) -> bool: ...
    def read_jsonl(self, key: str) -> list[dict[str, Any]]: ...
    def write_jsonl(self, key: str, rows: Iterable[Mapping[str, Any]]) -> None: ...
    def read_json(self, key: str) -> dict[str, Any]: ...
    def write_json(self, key: str, obj: Mapping[str, Any]) -> None: ...


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(_dumps(r) + "\n" for r in rows).encode("utf-8")


def _json_bytes(obj: Mapping[str, Any]) -> bytes:
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _parse_jsonl(data: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


class LocalStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError(f"key escapes store root: {key}")
        return path

    def _write(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            Path(tmp).replace(path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def read_jsonl(self, key: str) -> list[dict[str, Any]]:
        return _parse_jsonl(self._path(key).read_bytes())

    def write_jsonl(self, key: str, rows: Iterable[Mapping[str, Any]]) -> None:
        self._write(key, _jsonl_bytes(rows))

    def read_json(self, key: str) -> dict[str, Any]:
        return json.loads(self._path(key).read_text(encoding="utf-8"))

    def write_json(self, key: str, obj: Mapping[str, Any]) -> None:
        self._write(key, _json_bytes(obj))


class S3Store:
    def __init__(self, bucket: str, prefix: str = "", client: S3Client | None = None) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is None:
            import boto3

            client = boto3.client("s3")  # pyright: ignore[reportUnknownMemberType]
        self._client = client

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self._client.head_object(Bucket=self.bucket, Key=self._key(key))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        return True

    def _get(self, key: str) -> bytes:
        return self._client.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()

    def _put(self, key: str, data: bytes) -> None:  # single PUT == atomic
        self._client.put_object(Bucket=self.bucket, Key=self._key(key), Body=data)

    def read_jsonl(self, key: str) -> list[dict[str, Any]]:
        return _parse_jsonl(self._get(key))

    def write_jsonl(self, key: str, rows: Iterable[Mapping[str, Any]]) -> None:
        self._put(key, _jsonl_bytes(rows))

    def read_json(self, key: str) -> dict[str, Any]:
        return json.loads(self._get(key).decode("utf-8"))

    def write_json(self, key: str, obj: Mapping[str, Any]) -> None:
        self._put(key, _json_bytes(obj))
