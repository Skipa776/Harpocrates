#!/usr/bin/env python3
"""Restrict fresh socket/connect/send syscalls for a reviewed local command.

Linux/libseccomp only. Fails rather than running unconfined. The filter narrows
this process and its children; it changes no host settings or capabilities.
Not a general sandbox: inherited descriptors and alternate kernel interfaces
are outside this filter's claim. Only reviewed local rendering inputs are used.
"""
import ctypes
import ctypes.util
import errno
import os
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 scripts/offline_exec.py COMMAND [ARG ...]")
    library = ctypes.util.find_library("seccomp")
    if not library or sys.platform != "linux":
        raise SystemExit("offline execution unavailable: Linux libseccomp required")
    lib = ctypes.CDLL(library, use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    class Argument(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                    ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                         ctypes.c_uint, ctypes.POINTER(Argument)]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise SystemExit("cannot initialize offline filter")
    try:
        # AF_UNIX is local IPC; Node needs socketpair for child-process stdio.
        for name in (b"socket", b"socketpair"):
            syscall = lib.seccomp_syscall_resolve_name(name)
            comparison = Argument(0, 1, 1, 0)  # arg0 != AF_UNIX (SCMP_CMP_NE)
            if syscall < 0 or lib.seccomp_rule_add_array(context, 0x00050000 | errno.EPERM,
                                                        syscall, 1, ctypes.byref(comparison)) != 0:
                raise SystemExit("cannot build network-socket filter")
        for name in (b"connect", b"sendto", b"sendmsg", b"sendmmsg"):
            syscall = lib.seccomp_syscall_resolve_name(name)
            if syscall < 0 or lib.seccomp_rule_add(context, 0x00050000 | errno.EPERM, syscall, 0) != 0:
                raise SystemExit("cannot build offline filter")
        if lib.seccomp_load(context) != 0:
            raise SystemExit("cannot enforce offline filter")
    finally:
        lib.seccomp_release(context)
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
