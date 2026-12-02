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

# The three levels the GUI offers. 'high' is the ordinary priority every
# program starts with, not a raised one: raising priority above normal needs
# root on macOS and Linux, and a background analysis should never compete
# with the user's foreground work anyway.
#   level    nice (macOS/Linux)   Windows priority class
#   low      19 (the lowest)      IDLE
#   medium   10                   BELOW_NORMAL
#   high     unchanged (0)        unchanged (NORMAL)
LEVELS = ('low', 'medium', 'high')
NICE = {'low': 19, 'medium': 10}
IDLE_PRIORITY_CLASS = 0x00000040
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
WINDOWS_CLASS = {'low': IDLE_PRIORITY_CLASS, 'medium': BELOW_NORMAL_PRIORITY_CLASS}
# Lowest first, so "is it already at least this low" is a comparison.
WINDOWS_RANK = [IDLE_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS]


def set_priority(level):
    """Lower this process's CPU priority to `level` ('low', 'medium' or 'high').
    Never raises it: a process already started at a lower priority (with
    `nice -n 19`, say) stays there. Returns True on success."""
    if level not in LEVELS:
        raise ValueError(f'priority must be one of {LEVELS}, not {level!r}')
    if level == 'high':
        return True
    try:
        if sys.platform == 'win32':
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.GetPriorityClass.argtypes = [ctypes.c_void_p]
            kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            process = kernel32.GetCurrentProcess()
            target = WINDOWS_CLASS[level]
            current = kernel32.GetPriorityClass(process)
            if current in WINDOWS_RANK and WINDOWS_RANK.index(current) <= WINDOWS_RANK.index(target):
                return True
            return bool(kernel32.SetPriorityClass(process, target))

        current = os.getpriority(os.PRIO_PROCESS, 0)
        if NICE[level] > current:
            os.setpriority(os.PRIO_PROCESS, 0, NICE[level])
        return True
    except Exception:
        return False
