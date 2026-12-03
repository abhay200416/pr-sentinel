from __future__ import annotations

import io
import tarfile
from unittest.mock import MagicMock

import pytest
from docker.errors import DockerException, NotFound

from src import sandbox_server
from src.sandbox_server import DockerSandbox


def _make_tar_bytes(name: str, data: bytes | None, *, is_dir: bool = False) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name=name)
        if is_dir:
            info.type = tarfile.DIRTYPE
            tar.addfile(info)
        else:
            assert data is not None
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_sandbox_module_exposes_docker_sandbox() -> None:
    assert DockerSandbox is sandbox_server.DockerSandbox


def test_execute_handles_timeout_and_docker_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_container = MagicMock(id="abcdef1234567890")
    fake_container.exec_run.return_value = (0, b"ok\n\xff")
    fake_client = MagicMock()
    fake_client.containers.run.return_value = fake_container
    monkeypatch.setattr(sandbox_server.docker, "from_env", lambda: fake_client)

    sb = DockerSandbox()
    res = sb.execute("pytest -q", timeout=15)
    assert res.exit_code == 0
    assert "ok" in res.output
    assert fake_container.exec_run.call_args.kwargs["cmd"] == [
        "timeout",
        "-k",
        "5",
        "15",
        "/bin/bash",
        "-c",
        "pytest -q",
    ]

    bad_timeout = sb.execute("pytest -q", timeout=0)
    assert bad_timeout.exit_code == 1

    fake_container.exec_run.return_value = (124, b"partial")
    timed_out = sb.execute("sleep 60", timeout=2)
    assert timed_out.exit_code == 124
    assert "timed out after 2s" in timed_out.output

    fake_container.exec_run.side_effect = DockerException("boom")
    err = sb.execute("ls")
    assert err.exit_code == 1
    assert "Docker exec error" in err.output

    sb.terminate()
    fake_container.remove.assert_called_once_with(force=True)
    fake_client.close.assert_called_once()


def test_upload_and_download_files_handle_paths_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_container = MagicMock(id="abcdef1234567890")
    fake_container.exec_run.return_value = (0, b"")
    fake_client = MagicMock()
    fake_client.containers.run.return_value = fake_container
    monkeypatch.setattr(sandbox_server.docker, "from_env", lambda: fake_client)

    sb = DockerSandbox()

    upload_res = sb.upload_files([("sub/hello.py", b"print(1)\n"), ("", b"x")])
    assert upload_res[0].error is None
    assert upload_res[1].error == "invalid_path"
    fake_container.exec_run.assert_called_with(cmd=["mkdir", "-p", "/workspace/sub"], workdir="/workspace")
    put_dir, tar_buf = fake_container.put_archive.call_args.args
    assert put_dir == "/workspace/sub"
    with tarfile.open(fileobj=tar_buf, mode="r") as tar:
        assert tar.extractfile("hello.py").read() == b"print(1)\n"  # type: ignore[union-attr]

    fake_container.get_archive.side_effect = [
        ([_make_tar_bytes("hello.py", b"print(1)\n")], {}),
        ([_make_tar_bytes("dir", None, is_dir=True)], {}),
        NotFound("missing"),
    ]
    dl_res = sb.download_files(["sub/hello.py", "/workspace/dir", "missing.py"])
    assert dl_res[0].content == b"print(1)\n" and dl_res[0].error is None
    assert dl_res[1].content is None and dl_res[1].error == "is_directory"
    assert dl_res[2].content is None and dl_res[2].error == "file_not_found"
