import os
import re
from datetime import datetime

def get_ext(path):
    return os.path.splitext(path)[1].lower().lstrip('.')

class Timer:
    def __init__(self):
        self.time_start = datetime.now()
        self.time_end = datetime.now()

    def stop(self):
        self.time_end = datetime.now()

    def restart(self):
        self.time_start = datetime.now()

    def get_current(self):
        return datetime.now() - self.time_start

    def get_total(self, decimals=2):
        time_total = self.time_end - self.time_start
        total_formatted = time_total.total_seconds().__round__(decimals)

        return total_formatted


def search_dir(dir_in, extensions=None, on_broken_link=None, include_hidden_dirs=False):
    """Walk dir_in and yield matching paths one at a time (rather than
    collecting a full list first), so a caller processing thousands of files
    across a large/slow-to-stat tree can act on each match as it's found
    instead of blocking until the entire tree has been walked.

    Symlinked directories are followed, so an audio folder can be a set of
    links into recordings stored elsewhere. Each directory is entered once,
    by its real identity (device, inode): a link back to an ancestor would
    otherwise recurse forever, and two links to the same folder would
    analyze its audio twice. Subdirectories are walked in name order, so
    which of two such paths wins is stable from run to run.

    Files named '._*' are always skipped. They are macOS AppleDouble files:
    on a drive that can't store macOS metadata (a FAT/exFAT card, some
    network shares) macOS writes '._name.wav' beside 'name.wav' to hold it.
    The name carries the audio's extension, but the file holds no audio.

    Hidden folders (a name starting with '.') are skipped unless
    include_hidden_dirs is True. On a recorder's card or a shared drive they
    are usually system folders ('.Trashes', '.Spotlight-V100'), but someone
    can keep audio in one on purpose. dir_in itself is always walked, hidden
    or not: the choice to analyze it was explicit. Hidden files are not
    skipped, except for the '._' files above.

    Paths are yielded as walked, never resolved: the link's name, not its
    target's, is what build_ident turns into the result file's name.

    A matching path whose symlink target is missing is not yielded; it is
    passed to on_broken_link, if given, so the caller can say so.
    """
    if extensions is not None and not (extensions.__class__ is list and all(e.__class__ is str for e in extensions)):
        raise ValueError("input extensions should be None, or list of strings")

    patterns = None
    if extensions is not None:
        patterns = []
        for extension in extensions:
            if extension[-1] != "$":
                extension = extension + "$"
            patterns.append(re.compile(extension.lower()))

    def identity(path):
        try:
            st = os.stat(path)
        except OSError:
            return None
        return st.st_dev, st.st_ino

    seen = {identity(dir_in)}

    for root, dirs, files in os.walk(dir_in, followlinks=True):
        keep = []
        for d in sorted(dirs):
            if d.startswith('.') and not include_hidden_dirs:
                continue
            key = identity(os.path.join(root, d))
            if key is None or key in seen:
                continue
            seen.add(key)
            keep.append(d)
        dirs[:] = keep

        for file in files:
            if file.startswith('._'):
                continue
            path = os.path.join(root, file)
            if patterns is not None and not any(p.search(path.lower()) for p in patterns):
                continue
            if not os.path.exists(path):
                # Only a symlink can be listed and not exist: its target is gone.
                if on_broken_link is not None:
                    on_broken_link(path)
                continue
            yield path


def build_ident(path, root_dir, tag=None):
    """The path of an audio file relative to the audio directory, without its
    extension. This is the file's identity everywhere downstream: it names the
    result files and it's what the GUI shows.

    Both removals here are literal, not patterns. root_dir is a path the user
    chose, so it can hold regex metacharacters ('site+raw', 'a.b', a Windows
    backslash) that a regex would either misread or match too widely -- and it
    is only stripped from the front, where the walk put it, rather than
    wherever else it happens to appear in the path.
    """
    ident = path
    if root_dir and ident.startswith(root_dir):
        ident = ident[len(root_dir):]

    ident = os.path.splitext(ident)[0]

    if tag is not None:
        ident = ident.replace(tag, '')

    return ident.lstrip('/' + os.sep)
