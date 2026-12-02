"""Run the engine at a lower CPU priority, so an analysis yields the CPU to
whatever the user is doing in the foreground.

This is called once, early in the CLI's main process, before any worker is
started. The workers then inherit the lower priority without doing anything:

- POSIX (macOS, Linux): a child process inherits its parent's nice value. On
  Linux the nice value is really per thread, and a new thread inherits it from
  the thread that created it, so this has to run on the main thread before any
  other thread or process exists.
- Windows: a child process inherits the priority class of its parent when that
  class is BELOW_NORMAL or IDLE (CreateProcess documentation).

Lowering priority needs no privileges. This never raises an error: a
failure here leaves the engine running at normal priority, which is fine.

This changes only CPU scheduling. It does not affect how the GPU shares its
time, and it does not slow an analysis on an otherwise idle machine.
"""

import os
import sys

# nice 10 is the usual "background job" value on macOS and Linux, and
# BELOW_NORMAL is Windows' equivalent. Neither needs privileges to set.
NICE_TARGET = 10
IDLE_PRIORITY_CLASS = 0x00000040
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def lower_priority():
    """Lower this process's CPU priority to nice 10 (BELOW_NORMAL on Windows).
    A process that already runs lower (started with `nice -n 19`, say) is left
    alone. Returns True on success."""
    try:
        if sys.platform == 'win32':
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.GetPriorityClass.argtypes = [ctypes.c_void_p]
            kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            process = kernel32.GetCurrentProcess()
            if kernel32.GetPriorityClass(process) in (BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS):
                return True
            return bool(kernel32.SetPriorityClass(process, BELOW_NORMAL_PRIORITY_CLASS))

        current = os.getpriority(os.PRIO_PROCESS, 0)
        if NICE_TARGET > current:
            os.setpriority(os.PRIO_PROCESS, 0, NICE_TARGET)
        return True
    except Exception:
        return False
