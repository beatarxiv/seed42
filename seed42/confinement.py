"""OS-level process confinement for untrusted Python 3.13 DGP execution.

Provenance: adapted cleanly from `kenosis@a7738d6` (`kenosis/confinement.py` and
`kenosis/worker.py`).

`restrict` confines the calling process and any descendants for good, before any
submitted code enters the process. It requires no root, no container, and no
third-party package—only two Linux kernel features:

- Landlock (Linux 5.13+, ABI 1–6) refuses to open, list, stat, or modify any
  path outside the granted read/write sets (empty for Seed42 replay workers),
  blocks TCP bind/connect (ABI >= 4), and scopes abstract Unix sockets and
  signals (ABI >= 6).
- A seccomp-BPF filter blocks `socket()` (preventing path-based Unix sockets
  that Landlock does not filter), blocks `io_uring_setup()`, and kills x32 or
  mismatched-architecture syscall invocations on `x86_64` and `aarch64`.

Neither restriction can be undone and both survive `exec`. Open file descriptors
continue to work, so callers must hold only the intended IPC pipes before
confining.

`limit` caps virtual address space (`RLIMIT_AS`, default 4 GiB to accommodate
NumPy/SciPy shared-library mappings), CPU time (`RLIMIT_CPU`), file size
(`RLIMIT_FSIZE=0`), core dumps (`RLIMIT_CORE=0`), process/thread creation
(`RLIMIT_NPROC=0`), and new file descriptors (`RLIMIT_NOFILE=(0, 0)`).

`confine_worker` combines privilege dropping (when running as root),
`PR_SET_PDEATHSIG`, `restrict`, `limit`, and active `_must_fail` checks verifying
that opening files, listing directories, creating sockets, opening pipes, and
forking all fail at the kernel boundary.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import os
import platform
import resource
import signal
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


class ConfinementError(Exception):
    """Raised when a worker process cannot be confined and must not run code."""


# ----------------------------------------- Linux Landlock (ABI 1–6)
# Syscall numbers are uniform across Linux architectures supporting Landlock.
_SYS_CREATE_RULESET = 444
_SYS_ADD_RULE = 445
_SYS_RESTRICT_SELF = 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1

_PR_SET_PDEATHSIG = 1
_PR_SET_NO_NEW_PRIVS = 38

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_ALL_OF_ABI_1 = (1 << 13) - 1
_FS_REFER = 1 << 13  # ABI 2
_FS_TRUNCATE = 1 << 14  # ABI 3
_FS_IOCTL_DEV = 1 << 15  # ABI 5
_NET_BIND_AND_CONNECT_TCP = 0b11  # ABI 4
_SCOPE_ABSTRACT_UNIX_SOCKET_AND_SIGNAL = 0b11  # ABI 6

_FS_READ = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_FS_OF_A_FILE = _FS_EXECUTE | _FS_WRITE_FILE | _FS_READ_FILE | _FS_TRUNCATE | _FS_IOCTL_DEV

_NOBODY = 65534
DEFAULT_MEMORY_BYTES = 4 << 30  # 4 GiB RLIMIT_AS headroom for NumPy/SciPy mappings
DEFAULT_CPU_SECONDS = 10


def _libc() -> Any:
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.prctl.restype = ctypes.c_int
    return libc


def _check(result: int, what: str) -> int:
    if result < 0:
        import ctypes

        raise ConfinementError(f"{what} failed: {os.strerror(ctypes.get_errno())}")
    return result


def landlock_abi() -> int:
    """Return the kernel's Landlock ABI version, or 0 where Landlock is unavailable."""
    import ctypes

    if platform.system() != "Linux":
        return 0
    version = _libc().syscall(
        _SYS_CREATE_RULESET,
        None,
        ctypes.c_size_t(0),
        ctypes.c_uint32(_CREATE_RULESET_VERSION),
    )
    return max(0, int(version))


def _restrict_files(libc: Any, read: Iterable[str], write: Iterable[str]) -> None:
    import ctypes

    abi = landlock_abi()
    if abi < 1:
        raise ConfinementError("Landlock is not supported by this kernel")
    handled = _FS_ALL_OF_ABI_1
    if abi >= 2:
        handled |= _FS_REFER
    if abi >= 3:
        handled |= _FS_TRUNCATE
    if abi >= 5:
        handled |= _FS_IOCTL_DEV
    attributes = struct.pack("Q", handled)
    if abi >= 4:
        attributes += struct.pack("Q", _NET_BIND_AND_CONNECT_TCP)
    if abi >= 6:
        attributes += struct.pack("Q", _SCOPE_ABSTRACT_UNIX_SOCKET_AND_SIGNAL)
    ruleset = _check(
        libc.syscall(
            _SYS_CREATE_RULESET,
            attributes,
            ctypes.c_size_t(len(attributes)),
            ctypes.c_uint32(0),
        ),
        "landlock_create_ruleset",
    )
    try:
        for paths, rights in ((read, _FS_READ), (write, handled)):
            for path in paths:
                try:
                    beneath = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except FileNotFoundError:
                    continue
                try:
                    allowed = rights & handled & (~0 if os.path.isdir(path) else _FS_OF_A_FILE)
                    rule = struct.pack("=Qi", allowed, beneath)
                    _check(
                        libc.syscall(
                            _SYS_ADD_RULE,
                            ctypes.c_int(ruleset),
                            ctypes.c_int(_RULE_PATH_BENEATH),
                            rule,
                            ctypes.c_uint32(0),
                        ),
                        f"landlock_add_rule({path})",
                    )
                finally:
                    os.close(beneath)
        _check(
            libc.syscall(_SYS_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)),
            "landlock_restrict_self",
        )
    finally:
        os.close(ruleset)


# ----------------------------------------- Seccomp-BPF
@dataclass(frozen=True)
class _Machine:
    audit_arch: int
    socket: int  # syscall number for socket(2)


_MACHINES: dict[str, _Machine] = {
    "x86_64": _Machine(audit_arch=0xC000003E, socket=41),
    "aarch64": _Machine(audit_arch=0xC00000B7, socket=198),
}
_SYS_IO_URING_SETUP = 425  # can create sockets outside socket(2); uniform across arches
_X32_CALLS = 0x40000000  # x86-64 x32 ABI syscall bit

_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_LOAD, _IF_EQUAL, _IF_AT_LEAST, _RETURN = 0x20, 0x15, 0x35, 0x06
_NUMBER_OFFSET, _ARCH_OFFSET = 0, 4
_ALLOW = 0x7FFF0000
_KILL = 0x80000000
_REFUSE = 0x00050000 | 13  # SECCOMP_RET_ERRNO | EACCES


def _refuse_sockets(libc: Any) -> None:
    import ctypes

    arch = platform.machine()
    machine = _MACHINES.get(arch)
    if machine is None:
        raise ConfinementError(f"no seccomp socket filter is defined for {arch}")
    # Each BPF instruction is (code, jt, jf, k).
    steps = (
        (_LOAD, 0, 0, _ARCH_OFFSET),
        (_IF_EQUAL, 0, 5, machine.audit_arch),
        (_LOAD, 0, 0, _NUMBER_OFFSET),
        (_IF_AT_LEAST, 3, 0, _X32_CALLS),
        (_IF_EQUAL, 3, 0, machine.socket),
        (_IF_EQUAL, 2, 0, _SYS_IO_URING_SETUP),
        (_RETURN, 0, 0, _ALLOW),
        (_RETURN, 0, 0, _KILL),
        (_RETURN, 0, 0, _REFUSE),
    )
    code = b"".join(struct.pack("HBBI", *step) for step in steps)
    buffer = ctypes.create_string_buffer(code, len(code))

    class _SockFprog(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("steps", ctypes.c_void_p)]

    program = _SockFprog(len(steps), ctypes.addressof(buffer))
    _check(
        libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(program), 0, 0),
        "prctl(PR_SET_SECCOMP)",
    )


# ----------------------------------------- Active Verification Helpers
def _must_fail(what: str, attempt: Callable[[], object]) -> None:
    """Actively verify that a prohibited kernel operation fails with `OSError`."""
    try:
        attempt()
    except OSError:
        return
    raise ConfinementError(f"confined process could still {what}")


def _open_devnull() -> None:
    fd = os.open(os.devnull, os.O_RDONLY)
    os.close(fd)


def _open_pipe() -> None:
    r_fd, w_fd = os.pipe()
    os.close(r_fd)
    os.close(w_fd)


def _fork_child() -> None:
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)


# ----------------------------------------- Public API
def check_available() -> None:
    """Raise `ConfinementError` if OS confinement cannot be enforced on this host."""
    if landlock_abi() < 1:
        raise ConfinementError(
            "submitted code requires Linux 5.13+ with Landlock enabled for confinement"
        )
    arch = platform.machine()
    if arch not in _MACHINES:
        raise ConfinementError(f"no seccomp socket filter is defined for {arch}")


def drop_privileges() -> None:
    """Drop root privileges to `nobody` (65534:65534) so `RLIMIT_NPROC` applies."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        os.setgroups([])
        os.setresgid(_NOBODY, _NOBODY, _NOBODY)
        os.setresuid(_NOBODY, _NOBODY, _NOBODY)


def end_with_parent() -> None:
    """Ask the Linux kernel to send `SIGKILL` to this process when its parent exits."""
    if platform.system() != "Linux":
        return
    _check(
        _libc().prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0),
        "prctl(PR_SET_PDEATHSIG)",
    )


def restrict(read: Iterable[str] = (), write: Iterable[str] = ()) -> None:
    """Irreversibly confine this process via `PR_SET_NO_NEW_PRIVS`, Landlock, and seccomp-BPF."""
    check_available()
    libc = _libc()
    _check(libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)")
    _restrict_files(libc, read, write)
    _refuse_sockets(libc)


def limit(
    *,
    cpu_seconds: int = DEFAULT_CPU_SECONDS,
    memory_bytes: int = DEFAULT_MEMORY_BYTES,
    file_bytes: int = 0,
    no_new_fds: bool = True,
) -> None:
    """Apply irreversible POSIX resource limits to the calling process.

    `RLIMIT_CPU` uses `(soft, soft + 1)` so the kernel delivers `SIGXCPU` at the
    soft limit and `SIGKILL` one second later if caught.
    """
    if cpu_seconds < 1:
        raise ValueError("cpu_seconds must be at least 1")
    if memory_bytes < 1:
        raise ValueError("memory_bytes must be positive")
    if file_bytes < 0:
        raise ValueError("file_bytes must be non-negative")

    is_linux = platform.system() == "Linux"

    # RLIMIT_CPU gets a 1-second gap between SIGXCPU (soft) and SIGKILL (hard).
    _, cpu_already = resource.getrlimit(resource.RLIMIT_CPU)
    if cpu_already == resource.RLIM_INFINITY:
        cpu_soft, cpu_hard = cpu_seconds, cpu_seconds + 1
    else:
        cpu_soft = min(cpu_seconds, cpu_already)
        cpu_hard = min(cpu_seconds + 1, cpu_already)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_soft, cpu_hard))

    fixed_limits: list[tuple[int, int]] = [
        (resource.RLIMIT_AS, memory_bytes),
        (resource.RLIMIT_FSIZE, file_bytes),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NPROC, 0),
    ]
    if no_new_fds:
        fixed_limits.append((resource.RLIMIT_NOFILE, 0))

    for kind, requested in fixed_limits:
        _, already = resource.getrlimit(kind)
        most = requested if already == resource.RLIM_INFINITY else min(requested, already)
        try:
            resource.setrlimit(kind, (most, most))
        except (OSError, ValueError):
            if is_linux:
                raise


def confine_worker(
    *,
    cpu_seconds: int = DEFAULT_CPU_SECONDS,
    memory_bytes: int = DEFAULT_MEMORY_BYTES,
    file_bytes: int = 0,
) -> None:
    """Apply full OS confinement and actively verify every boundary with `_must_fail`."""
    import _socket

    drop_privileges()
    end_with_parent()
    restrict(read=(), write=())

    def _open_unix_socket() -> None:
        sock = _socket.socket(_socket.AF_UNIX)
        sock.close()

    def _open_inet_socket() -> None:
        sock = _socket.socket(_socket.AF_INET)
        sock.close()

    _must_fail("open a file", _open_devnull)
    _must_fail("list a directory", lambda: os.listdir("/"))
    _must_fail("open a unix socket", _open_unix_socket)
    _must_fail("open an inet socket", _open_inet_socket)

    limit(
        cpu_seconds=cpu_seconds,
        memory_bytes=memory_bytes,
        file_bytes=file_bytes,
        no_new_fds=True,
    )

    _must_fail("open a pipe", _open_pipe)
    _must_fail("start a process", _fork_child)
