"""KataGo Analysis Engine subprocess wrapper and model auto-discovery."""

from __future__ import annotations

import collections
import contextlib
import json
import logging
import math
import os
import pathlib
import queue
import shlex
import shutil
import subprocess
import threading
import time
import types
from collections.abc import Callable
from typing import Any

from e_val import analysis_query

_LOGGER = logging.getLogger(__name__)

_READY_SENTINEL = "ready to begin handling requests"
_DEFAULT_STARTUP_TIMEOUT_SECS = 120.0
MAX_STARTUP_TIMEOUT_SECS = 86400.0
_SHUTDOWN_TIMEOUT_SECS = 5.0
_STDERR_BUFFER_LINES = 50
_MODEL_PATTERNS: tuple[str, ...] = (
    "kata1-*.bin.gz",
    "kata1-*.txt.gz",
    "g170-*.bin.gz",
    "*.bin.gz",
    "*.txt.gz",
)


class AnalysisEngineError(RuntimeError):
    """Raised when KataGo cannot start, crashes, or returns an error."""


def _is_explicit_path(path_str: str) -> bool:
    """Returns True if ``path_str`` contains a path separator."""
    separators: tuple[str | None, ...] = ("/", os.sep, os.altsep)
    return any(sep in path_str for sep in separators if sep)


def resolve_katago_executable(katago_path: str | pathlib.Path) -> str:
    """Resolves a KataGo executable path or command on ``PATH``.

    ``pathlib.Path`` objects and strings that contain a path separator resolve
    as explicit paths to an absolute path without symlink resolution. Bare
    strings search ``PATH`` and do not check the current working directory on
    POSIX.

    Args:
        katago_path: Explicit path to the KataGo binary or executable name.

    Returns:
        Resolved executable path string.

    Raises:
        AnalysisEngineError: If the executable cannot be found.
    """
    path_str = str(katago_path)
    if isinstance(katago_path, pathlib.Path) or _is_explicit_path(path_str):
        candidate = pathlib.Path(path_str)
        if candidate.is_file():
            return str(candidate.absolute())
    else:
        which_match = shutil.which(path_str)
        if which_match:
            return str(pathlib.Path(which_match).absolute())
    raise AnalysisEngineError(
        f"KataGo executable not found at {path_str!r}. "
        "Download KataGo and pass -k/--katago pointing to the binary."
    )


def find_model_path(
    model_path: str | pathlib.Path | None,
    katago_path: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Validates an explicit model path or auto-detects a KataGo neural net.

    Searches the KataGo binary's directory, ``./katago_bin``, and the current
    working directory for ``kata1-*``, ``g170-*``, ``*.bin.gz``, or
    ``*.txt.gz`` model files.

    Args:
        model_path: Explicit path provided by the user, or ``None`` to
            auto-detect.
        katago_path: Optional path to the KataGo binary whose parent directory
            should also be searched.

    Returns:
        Path to a valid model file.

    Raises:
        AnalysisEngineError: If the explicit path does not exist or no model
            could be auto-detected.
    """
    if model_path is not None:
        explicit = pathlib.Path(model_path)
        if not explicit.is_file():
            raise AnalysisEngineError(
                f"KataGo model file not found: {explicit}"
            )
        return explicit

    search_dirs: list[pathlib.Path] = []
    if katago_path is not None:
        katago_parent = pathlib.Path(katago_path).parent
        if katago_parent.is_dir():
            search_dirs.append(katago_parent)
    for default_dir in (pathlib.Path("./katago_bin"), pathlib.Path(".")):
        if default_dir.is_dir() and default_dir not in search_dirs:
            search_dirs.append(default_dir)

    for directory in search_dirs:
        for pattern in _MODEL_PATTERNS:
            matches = sorted(
                (p for p in directory.glob(pattern) if p.is_file()),
                reverse=True,
            )
            if matches:
                if len(matches) > 1:
                    _LOGGER.warning(
                        "Multiple KataGo models matched %s in %s; using %s. "
                        "Pass -m/--model to select a specific file.",
                        pattern,
                        directory,
                        matches[0],
                    )
                _LOGGER.info("Auto-detected KataGo model: %s", matches[0])
                return matches[0]

    searched = ", ".join(str(d) for d in search_dirs) or "."
    raise AnalysisEngineError(
        f"No KataGo model specified or auto-detected in [{searched}]. "
        "Download a KataGo network (.bin.gz or .txt.gz) and pass -m/--model."
    )


class AnalysisEngine:
    """Manages a persistent KataGo ``analysis`` subprocess.

    Separates ``stderr`` (engine logs and startup readiness) from ``stdout``
    (JSON responses) so log output never corrupts JSON parsing. Always use as a
    context manager or call :meth:`close` when finished.

    Args:
        katago_path: Path to the KataGo executable (or command on ``PATH``).
        config_path: Path to a KataGo analysis ``.cfg`` file.
        model_path: Optional path to a KataGo neural net model (auto-detected
            when ``None``).
        startup_timeout: Maximum seconds to wait for KataGo readiness
            (finite, strictly positive, up to 86400s).

    Raises:
        ValueError: If ``startup_timeout`` is not a finite positive number
            within bounds.
        AnalysisEngineError: If required paths are missing or KataGo fails to
            start within ``startup_timeout``.
    """

    def __init__(
        self,
        katago_path: str | pathlib.Path,
        config_path: str | pathlib.Path,
        model_path: str | pathlib.Path | None = None,
        *,
        startup_timeout: float = _DEFAULT_STARTUP_TIMEOUT_SECS,
    ) -> None:
        if (
            not math.isfinite(startup_timeout)
            or startup_timeout <= 0
            or startup_timeout > MAX_STARTUP_TIMEOUT_SECS
        ):
            raise ValueError(
                "startup_timeout must be a finite number in "
                f"(0, {MAX_STARTUP_TIMEOUT_SECS:g}], got {startup_timeout!r}."
            )

        resolved_katago = resolve_katago_executable(katago_path)
        resolved_config = pathlib.Path(config_path)
        if not resolved_config.is_file():
            raise AnalysisEngineError(
                f"KataGo analysis config file not found: {resolved_config}. "
                "Pass -a/--analysis-config pointing to a valid .cfg file."
            )
        resolved_model = find_model_path(model_path, resolved_katago)

        self._queries: dict[str, analysis_query.AnalysisQuery] = {}
        self._stdout_queue: queue.Queue[str] = queue.Queue()
        self._stderr_lines: collections.deque[str] = collections.deque(
            maxlen=_STDERR_BUFFER_LINES
        )
        self._stderr_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._is_ready = False
        self._closed = False

        cmd = [
            resolved_katago,
            "analysis",
            "-config",
            str(resolved_config),
            "-model",
            str(resolved_model),
        ]
        _LOGGER.info("Starting KataGo analysis engine: %s", shlex.join(cmd))
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            raise AnalysisEngineError(
                f"Failed to launch KataGo ({resolved_katago}): {exc}"
            ) from exc

        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="katago-stderr-reader",
            daemon=True,
        )
        self._stderr_thread.start()
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout,
            name="katago-stdout-reader",
            daemon=True,
        )
        self._stdout_thread.start()

        if not self._ready_event.wait(timeout=startup_timeout):
            self.close(force_terminate=True)
            raise AnalysisEngineError(
                f"Timed out after {startup_timeout:g}s waiting for KataGo "
                f"to start.\n{self._format_stderr_tail()}"
            )

        if not self._is_ready:
            exit_code = self._reap_exit_code()
            self.close(force_terminate=True)
            raise AnalysisEngineError(
                f"KataGo exited prematurely during startup "
                f"(exit code {exit_code}).\n{self._format_stderr_tail()}"
            )

        _LOGGER.info("KataGo analysis engine is online.")

    def __enter__(self) -> AnalysisEngine:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        self.close()

    def _reap_exit_code(self) -> int | None:
        """Waits briefly for an exiting process so returncode is populated."""
        code = self._proc.poll()
        if code is not None:
            return code
        try:
            return self._proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            return self._proc.poll()

    def _drain_stderr(self) -> None:
        """Continuously drains KataGo stderr to avoid pipe deadlocks."""
        stderr = self._proc.stderr
        if stderr is None:
            self._ready_event.set()
            return
        try:
            for line in stderr:
                stripped = line.rstrip()
                if stripped:
                    with self._stderr_lock:
                        self._stderr_lines.append(stripped)
                    _LOGGER.debug("KataGo: %s", stripped)
                    if _READY_SENTINEL in stripped.lower():
                        self._is_ready = True
                        self._ready_event.set()
        finally:
            self._ready_event.set()

    def _drain_stdout(self) -> None:
        """Reads KataGo stdout lines into a queue for bounded polling."""
        stdout = self._proc.stdout
        if stdout is None:
            self._stdout_queue.put("")
            return
        try:
            for line in stdout:
                self._stdout_queue.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._stdout_queue.put("")

    def _read_stdout_line(
        self,
        deadline: float | None,
        *,
        allow_immediate: bool,
        timeout_label: str,
    ) -> str:
        """Reads one line from the stdout queue before ``deadline``."""
        if deadline is None:
            return self._stdout_queue.get()
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                if not allow_immediate:
                    raise queue.Empty
                return self._stdout_queue.get_nowait()
            return self._stdout_queue.get(timeout=remaining)
        except queue.Empty as exc:
            raise AnalysisEngineError(
                f"Timed out after {timeout_label} waiting for a KataGo "
                f"result.\n{self._format_stderr_tail()}"
            ) from exc

    def _format_stderr_tail(self) -> str:
        """Formats recent KataGo stderr lines for error diagnostics."""
        with self._stderr_lock:
            if not self._stderr_lines:
                return "(no stderr output captured)"
            lines = "\n".join(self._stderr_lines)
        return f"Recent KataGo output:\n{lines}"

    def submit_query(self, query: analysis_query.AnalysisQuery) -> None:
        """Submits a query line to KataGo's stdin.

        Args:
            query: Configured :class:`AnalysisQuery`.

        Raises:
            AnalysisEngineError: If the engine is closed or has terminated.
        """
        stdin = self._proc.stdin
        if self._closed or self._proc.poll() is not None or stdin is None:
            raise AnalysisEngineError(
                "Cannot submit query: KataGo process is not running.\n"
                f"{self._format_stderr_tail()}"
            )
        self._queries[query.query_id] = query
        payload = query.to_json()
        _LOGGER.debug("Submitting KataGo query %s", query.query_id)
        try:
            stdin.write(payload + "\n")
            stdin.flush()
        except OSError as exc:
            raise AnalysisEngineError(
                f"Failed to send query to KataGo: {exc}\n"
                f"{self._format_stderr_tail()}"
            ) from exc

    def poll_result(
        self, timeout: float | None = None
    ) -> tuple[dict[str, Any], int | None]:
        """Reads stdout until the next final KataGo analysis result arrives.

        Warnings and intermediate ``isDuringSearch`` updates are logged and
        skipped automatically. Error responses raise
        :class:`AnalysisEngineError`.

        Args:
            timeout: Optional maximum seconds to wait for a final result.
                ``None`` waits with no limit. When the deadline expires, unread
                lines in the queue stay unread, so ``timeout=0`` can time out
                if an interim line sits before the final result.

        Returns:
            A pair ``(payload, completed_game_turn)`` where
            ``completed_game_turn`` is the mapped game turn number (or ``None``
            for responses not tied to a registered query turn).

        Raises:
            ValueError: If ``timeout`` is negative or not finite.
            AnalysisEngineError: If KataGo exits unexpectedly, times out, or
                reports an error.
        """
        deadline: float | None = None
        timeout_label = ""
        if timeout is not None:
            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError(
                    "timeout must be a finite non-negative number, "
                    f"got {timeout!r}."
                )
            deadline = time.monotonic() + timeout
            timeout_label = f"{timeout:g}s"
        if self._proc.stdout is None:
            raise AnalysisEngineError("KataGo stdout pipe is unavailable.")
        allow_immediate = True
        while True:
            line = self._read_stdout_line(
                deadline,
                allow_immediate=allow_immediate,
                timeout_label=timeout_label,
            )
            allow_immediate = False
            if line == "":
                self._stdout_queue.put("")
                exit_code = self._reap_exit_code()
                raise AnalysisEngineError(
                    f"KataGo closed stdout unexpectedly "
                    f"(exit code {exit_code}).\n{self._format_stderr_tail()}"
                )
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                _LOGGER.warning(
                    "Ignoring non-JSON line from KataGo: %s", stripped
                )
                continue

            if not isinstance(payload, dict):
                _LOGGER.warning(
                    "Ignoring unexpected JSON payload from KataGo: %r", payload
                )
                continue

            if "error" in payload:
                field_info = (
                    f" (field={payload['field']})" if "field" in payload else ""
                )
                id_info = f" [id={payload['id']}]" if "id" in payload else ""
                raise AnalysisEngineError(
                    f"KataGo error{id_info}{field_info}: {payload['error']}"
                )

            if "warning" in payload:
                _LOGGER.warning(
                    "KataGo warning [id=%s, field=%s]: %s",
                    payload.get("id", "?"),
                    payload.get("field", "?"),
                    payload["warning"],
                )
                continue

            if payload.get("isDuringSearch", False):
                continue

            completed_turn: int | None = None
            query_id = payload.get("id")
            turn_number = payload.get("turnNumber")
            if (
                isinstance(query_id, str)
                and query_id in self._queries
                and isinstance(turn_number, int)
                and not isinstance(turn_number, bool)
            ):
                completed_turn = self._queries[query_id].set_result(
                    turn_number, payload
                )
            return payload, completed_turn

    def analyze(
        self,
        query: analysis_query.AnalysisQuery,
        *,
        on_turn_complete: Callable[[int], None] | None = None,
    ) -> None:
        """Submits ``query`` and blocks until all its turns complete.

        Args:
            query: Query to submit and wait on.
            on_turn_complete: Optional callback invoked with each completed
                game turn number belonging to ``query``.

        Raises:
            AnalysisEngineError: If KataGo fails or returns an error.
        """
        self.submit_query(query)
        while not query.has_all_results():
            payload, completed_turn = self.poll_result()
            if (
                completed_turn is not None
                and payload.get("id") == query.query_id
                and on_turn_complete is not None
            ):
                on_turn_complete(completed_turn)

    def close(self, *, force_terminate: bool = False) -> None:
        """Shuts down the KataGo subprocess cleanly.

        Args:
            force_terminate: If True, sends SIGTERM immediately rather than
                waiting for a graceful stdin-EOF exit (used after startup
                timeouts).
        """
        if self._closed:
            return
        self._closed = True

        if self._proc.stdin is not None:
            with contextlib.suppress(OSError):
                self._proc.stdin.close()

        if force_terminate and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    _LOGGER.warning("KataGo process did not exit after kill.")
        else:
            try:
                self._proc.wait(timeout=_SHUTDOWN_TIMEOUT_SECS)
            except subprocess.TimeoutExpired:
                _LOGGER.warning("Terminating unresponsive KataGo process.")
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    try:
                        self._proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        _LOGGER.warning(
                            "KataGo process did not exit after kill."
                        )

        for stream in (self._proc.stdout, self._proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()

        self._stderr_thread.join(timeout=1.0)
        self._stdout_thread.join(timeout=1.0)
