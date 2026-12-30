"""Cross-platform process resource limits: Linux PGID /proc + bwrap and Windows Job Object.

- On Linux: PGID-wide /proc VmRSS monitoring, SIGKILL process-group teardown, and optional bwrap.
- On Windows (sys.platform == 'win32'): real Win32 Job Object via
  ctypes.WinDLL("kernel32", use_last_error=True) with explicit 64-bit-safe argtypes/restype
  (CreateJobObjectW, SetInformationJobObject with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE and
  JOB_OBJECT_LIMIT_JOB_MEMORY, AssignProcessToJobObject, and QueryInformationJobObject
  reading PeakJobMemoryUsed / WorkingSetSize).
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

_LOGGER = logging.getLogger(__name__)
from typing import Any

# Win32 Job Object & Process constants
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

# Pointer-sized Win32 aliases (8 bytes on 64-bit, 4 bytes on 32-bit; never c_int for HANDLE)
HANDLE = ctypes.c_void_p
LPVOID = ctypes.c_void_p
DWORD = ctypes.c_uint32
BOOL = ctypes.c_int
SIZE_T = ctypes.c_size_t


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_KERNEL32_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "CreateJobObjectW": ([LPVOID, ctypes.c_wchar_p], HANDLE),
    "SetInformationJobObject": ([HANDLE, ctypes.c_int, LPVOID, DWORD], BOOL),
    "AssignProcessToJobObject": ([HANDLE, HANDLE], BOOL),
    "QueryInformationJobObject": (
        [HANDLE, ctypes.c_int, LPVOID, DWORD, ctypes.POINTER(DWORD)],
        BOOL,
    ),
    "OpenProcess": ([DWORD, BOOL, DWORD], HANDLE),
    "TerminateJobObject": ([HANDLE, ctypes.c_uint32], BOOL),
    "CloseHandle": ([HANDLE], BOOL),
}

_PSAPI_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "GetProcessMemoryInfo": ([HANDLE, LPVOID, DWORD], BOOL),
}

_CACHED_KERNEL32: Any | None = None
_CACHED_PSAPI: Any | None = None


def _configure_kernel32_api(kernel32: Any) -> Any:
    """Attach explicit 64-bit-safe argtypes and restype to every used kernel32 function."""
    for func_name, (argtypes, restype) in _KERNEL32_SIGNATURES.items():
        fn = getattr(kernel32, func_name)
        fn.argtypes = list(argtypes)
        fn.restype = restype
    return kernel32


def _configure_psapi_api(psapi: Any) -> Any:
    """Attach explicit 64-bit-safe argtypes and restype to every used psapi function."""
    for func_name, (argtypes, restype) in _PSAPI_SIGNATURES.items():
        fn = getattr(psapi, func_name)
        fn.argtypes = list(argtypes)
        fn.restype = restype
    return psapi


def _get_kernel32() -> Any:
    """Lazily load and configure kernel32 with use_last_error=True on Windows."""
    global _CACHED_KERNEL32
    if _CACHED_KERNEL32 is None:
        if sys.platform != "win32":
            raise RuntimeError("kernel32 is only available on Windows (sys.platform == 'win32')")
        dll = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        _CACHED_KERNEL32 = _configure_kernel32_api(dll)
    return _CACHED_KERNEL32


def _get_psapi() -> Any:
    """Lazily load and configure psapi with use_last_error=True on Windows."""
    global _CACHED_PSAPI
    if _CACHED_PSAPI is None:
        if sys.platform != "win32":
            raise RuntimeError("psapi is only available on Windows (sys.platform == 'win32')")
        dll = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined]
        _CACHED_PSAPI = _configure_psapi_api(dll)
    return _CACHED_PSAPI


def get_platform_limits_backend(platform_name: str | None = None) -> str:
    """Return the active resource-limit backend identifier for the given or current platform."""
    plat = (platform_name or sys.platform).lower()
    if plat == "win32":
        return "windows_job_object"
    if plat.startswith("linux"):
        return "linux_proc_pgid"
    return "posix_basic"


def read_single_pid_rss_kb(pid: int) -> int:
    """Read VmRSS in KiB for a single PID from Linux /proc/<pid>/status."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except OSError:
        return 0
    return 0


def read_proc_pgid(pid: int) -> int | None:
    """Read the process group ID (PGID) of a Linux PID from /proc/<pid>/stat."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        content = stat_path.read_text(encoding="utf-8", errors="ignore")
        rparen = content.rfind(")")
        if rparen == -1:
            return None
        fields = content[rparen + 2 :].split()
        # fields[0]=state, fields[1]=ppid, fields[2]=pgrp
        if len(fields) >= 3:
            return int(fields[2])
    except (OSError, ValueError):
        return None
    return None


def read_proc_rss_mib(pgid_or_pid: int) -> float:
    """Sum VmRSS in MiB across the entire process group (PGID) on Linux."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0.0

    total_kb = 0
    matched_any = False
    try:
        for entry in proc_root.iterdir():
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            pgrp = read_proc_pgid(pid)
            if pgrp == pgid_or_pid:
                matched_any = True
                total_kb += read_single_pid_rss_kb(pid)
    except OSError:
        pass

    if not matched_any:
        total_kb = read_single_pid_rss_kb(pgid_or_pid)
    return total_kb / 1024.0


def kill_process_tree(proc: subprocess.Popen) -> None:
    """Forcefully terminate a subprocess and its process group."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            return


def wrap_with_bwrap(cmd: list[str], forge_path: Path) -> list[str]:
    """Wrap command in Linux bubblewrap with read-only root, writable forge_path, and --unshare-net."""
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        raise FileNotFoundError("bubblewrap (bwrap) is not installed on this host")
    return [
        bwrap_bin,
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--bind", str(forge_path), str(forge_path),
        "--unshare-net",
        "--die-with-parent",
        "--",
        *cmd,
    ]


class WindowsJobObject:
    """Win32 Job Object controller using ctypes.WinDLL('kernel32', use_last_error=True)."""

    def __init__(self, max_memory_bytes: int | None = None):
        if sys.platform != "win32":
            raise RuntimeError("WindowsJobObject is only supported on Windows (sys.platform == 'win32')")

        self._kernel32 = _get_kernel32()
        self._psapi = _get_psapi()
        self._handle = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise OSError(f"CreateJobObjectW failed (winerror={ctypes.get_last_error()})")

        self._assigned_pid: int | None = None
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if max_memory_bytes is not None and max_memory_bytes > 0:
            flags |= JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = int(max_memory_bytes)
        info.BasicLimitInformation.LimitFlags = flags

        ok = self._kernel32.SetInformationJobObject(
            self._handle,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            self.close()
            raise OSError(f"SetInformationJobObject failed (winerror={ctypes.get_last_error()})")

    def assign_process(self, pid: int) -> None:
        proc_handle = self._kernel32.OpenProcess(
            PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION,
            0,
            int(pid),
        )
        if not proc_handle:
            raise OSError(f"OpenProcess({pid}) failed (winerror={ctypes.get_last_error()})")
        try:
            ok = self._kernel32.AssignProcessToJobObject(self._handle, proc_handle)
            if not ok:
                raise OSError(f"AssignProcessToJobObject failed (winerror={ctypes.get_last_error()})")
            self._assigned_pid = int(pid)
        finally:
            self._kernel32.CloseHandle(proc_handle)

    def query_memory_mib(self) -> float:
        """Return PeakJobMemoryUsed in MiB via QueryInformationJobObject (fallback: WorkingSetSize)."""
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ret_len = ctypes.c_uint32(0)
        ok = self._kernel32.QueryInformationJobObject(
            self._handle,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
            ctypes.byref(ret_len),
        )
        if ok and info.PeakJobMemoryUsed > 0:
            return float(info.PeakJobMemoryUsed) / (1024.0 * 1024.0)

        if self._assigned_pid is not None:
            proc_handle = self._kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION,
                0,
                self._assigned_pid,
            )
            if proc_handle:
                try:
                    pmc = PROCESS_MEMORY_COUNTERS()
                    pmc.cb = ctypes.sizeof(pmc)
                    if self._psapi.GetProcessMemoryInfo(proc_handle, ctypes.byref(pmc), pmc.cb):
                        return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
                finally:
                    self._kernel32.CloseHandle(proc_handle)
        return 0.0

    def terminate(self, exit_code: int = 1) -> None:
        if self._handle:
            self._kernel32.TerminateJobObject(self._handle, int(exit_code))

    def close(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


class ProcessResourceGuard:
    """Platform-unified resource monitor and process-tree killer for worker subprocesses."""

    def __init__(self, proc: subprocess.Popen, *, max_rss_mib: float = 0.0):
        self.proc = proc
        self.backend = get_platform_limits_backend()
        self._win_job: WindowsJobObject | None = None
        self.attach_failed: bool = False
        self.attach_error: str = ""
        if self.backend == "windows_job_object":
            max_bytes = int(max_rss_mib * 1024 * 1024) if max_rss_mib > 0 else None
            job = WindowsJobObject(max_memory_bytes=max_bytes)
            try:
                job.assign_process(proc.pid)
                self._win_job = job
            except OSError as exc:
                job.close()
                if proc.poll() is not None:
                    self.attach_failed = True
                    self.attach_error = str(exc)
                    _LOGGER.debug(
                        "ProcessResourceGuard skipped WindowsJobObject attach for already-exited pid=%s: %s",
                        proc.pid,
                        exc,
                    )
                else:
                    raise

    def read_rss_mib(self) -> float:
        if self._win_job is not None:
            return self._win_job.query_memory_mib()
        if self.backend == "linux_proc_pgid":
            return read_proc_rss_mib(self.proc.pid)
        return 0.0

    def kill(self) -> None:
        if self._win_job is not None:
            self._win_job.terminate(exit_code=1)
        kill_process_tree(self.proc)

    def close(self) -> None:
        if self._win_job is not None:
            self._win_job.close()
            self._win_job = None
