from __future__ import annotations

import io
import posixpath
import tarfile

import docker
from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox
from docker.errors import APIError, DockerException, NotFound

from src.logging import get_logger
    

logger = get_logger(__name__)

_WORKSPACE_ROOT = "/workspace"


def _resolve_container_path(path: str) -> str:
    """Resolve relative paths against `/workspace` using POSIX rules."""
    if not path or "\x00" in path:
        raise ValueError("invalid_path")
    joined = path if path.startswith("/") else posixpath.join(_WORKSPACE_ROOT, path)
    return posixpath.normpath(joined)


class DockerSandbox(BaseSandbox):
    """Empty, multi-language Docker sandbox where the AI agent clones, tests, and fixes code."""

    def __init__(
        self,
        image: str = "nikolaik/python-nodejs:python3.11-nodejs20",
        mem_limit: str = "2g",
    ) -> None:
        logger.info("Booting Docker sandbox (%s)...", image)
        self.client = docker.from_env()
        try:
            self.container = self.client.containers.run(
                image=image,
                command="tail -f /dev/null",
                detach=True,
                working_dir=_WORKSPACE_ROOT,
                mem_limit=mem_limit,
                nano_cpus=1_000_000_000,
                pids_limit=256,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
            )
        except DockerException:
            logger.exception("Failed to start Docker sandbox container (%s)", image)
            self.client.close()
            raise
        logger.info("Sandbox ready. Container ID: %s", self.id[:12])

    @property
    def id(self) -> str:
        return self.container.id

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        if timeout is not None and (isinstance(timeout, bool) or timeout <= 0):
            return ExecuteResponse(
                output="Error: timeout must be a positive integer.",
                exit_code=1,
                truncated=False,
            )

        logger.debug("[Sandbox %s] $ %s", self.id[:8], command)
        cmd = ["/bin/bash", "-c", command]
        if timeout is not None:
            cmd = ["timeout", "-k", "5", str(int(timeout)), *cmd]

        try:
            exit_code, output = self.container.exec_run(cmd=cmd, workdir=_WORKSPACE_ROOT)
        except DockerException as exc:
            logger.exception("Docker exec failed in sandbox %s", self.id[:12])
            return ExecuteResponse(
                output=f"Docker exec error: {exc}",
                exit_code=1,
                truncated=False,
            )

        text = (output or b"").decode("utf-8", errors="replace")
        if timeout is not None and exit_code == 124:
            text = f"{text}\n[Command timed out after {timeout}s]".lstrip("\n")
        return ExecuteResponse(output=text, exit_code=exit_code, truncated=False)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for path, content in files:
            try:
                container_path = _resolve_container_path(path)
                target_dir = posixpath.dirname(container_path) or "/"
                filename = posixpath.basename(container_path)
                if not filename or filename in (".", ".."):
                    raise ValueError("invalid_path")

                mkdir_exit, mkdir_out = self.container.exec_run(
                    cmd=["mkdir", "-p", target_dir],
                    workdir=_WORKSPACE_ROOT,
                )
                if mkdir_exit != 0:
                    err = (mkdir_out or b"").decode("utf-8", errors="replace").strip()
                    responses.append(
                        FileUploadResponse(
                            path=path,
                            error="permission_denied" if "permission denied" in err.lower() else (err or "mkdir_failed"),
                        )
                    )
                    continue

                tar_stream = io.BytesIO()
                with tarfile.open(fileobj=tar_stream, mode="w") as tar:
                    info = tarfile.TarInfo(name=filename)
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
                tar_stream.seek(0)

                self.container.put_archive(target_dir, tar_stream)
                responses.append(FileUploadResponse(path=path, error=None))
            except ValueError as exc:
                responses.append(FileUploadResponse(path=path, error=str(exc)))
            except NotFound:
                responses.append(FileUploadResponse(path=path, error="file_not_found"))
            except (APIError, DockerException, tarfile.TarError, OSError) as exc:
                logger.warning("upload_files failed for %s: %s", path, exc)
                responses.append(FileUploadResponse(path=path, error=str(exc)))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for path in paths:
            try:
                container_path = _resolve_container_path(path)
                bits, _ = self.container.get_archive(container_path)
                tar_stream = io.BytesIO(b"".join(bits))
                with tarfile.open(fileobj=tar_stream, mode="r") as tar:
                    members = tar.getmembers()
                    if not members:
                        responses.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
                        continue
                    member = members[0]
                    if member.isdir():
                        responses.append(FileDownloadResponse(path=path, content=None, error="is_directory"))
                        continue
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        responses.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
                        continue
                    responses.append(FileDownloadResponse(path=path, content=extracted.read(), error=None))
            except ValueError as exc:
                responses.append(FileDownloadResponse(path=path, content=None, error=str(exc)))
            except NotFound:
                responses.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
            except (APIError, DockerException, tarfile.TarError, OSError) as exc:
                logger.warning("download_files failed for %s: %s", path, exc)
                responses.append(FileDownloadResponse(path=path, content=None, error=str(exc)))
        return responses

    def terminate(self) -> None:
        logger.info("Destroying sandbox container: %s", self.id[:12])
        try:
            self.container.remove(force=True)
        except NotFound:
            logger.debug("Sandbox container %s already removed", self.id[:12])
        except DockerException:
            logger.warning("Failed to remove sandbox container %s", self.id[:12], exc_info=True)
        finally:
            self.client.close()
