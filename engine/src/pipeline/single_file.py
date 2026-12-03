"""Single-file mode: an audio *file* given where a folder is expected.

A run is always a folder walk underneath; a single file is that walk narrowed
to one name (Analyzer's `only`), rooted at the file's own folder. So its ident
is its bare name, and a result written into an output folder lands at
`<dir_out>/<name>_buzzdetect.csv`, exactly where a whole-folder run over the
file's folder would put it.

The output can instead name a .csv file, which is then the result itself, with
the run's manifest and log beside it in that file's folder. Anything else that
is a file is refused: the output is either a folder or a .csv.
"""

import os
from dataclasses import dataclass

MSG_OUTPUT_KIND = 'Output must either be a directory or a .csv file'
MSG_CSV_NEEDS_FILE = 'A .csv output needs a single audio file as input, not a folder'


@dataclass
class RunPaths:
    dir_audio: str
    dir_out: str | None
    only: list | None
    # The result file itself, when the output named one; else None and the
    # result goes in dir_out under its ident.
    results_csv: str | None


def is_csv(path):
    return path.lower().endswith('.csv')


def resolve_run_paths(dir_audio, dir_out, only=None, results_csv=None):
    """What to walk, where to write, and which files: the CLI's input and output
    paths turned into the Analyzer's.

    Already-resolved paths pass through unchanged (a folder in, a folder out,
    any `results_csv` kept), so calling this twice is harmless. Raises
    ValueError with a message for the user when the paths can't be a run.
    """
    if results_csv is not None or not os.path.isfile(dir_audio):
        # A folder in. Output must be a folder too.
        if results_csv is None and dir_out is not None and not os.path.isdir(dir_out):
            if is_csv(dir_out):
                raise ValueError(MSG_CSV_NEEDS_FILE)
            if os.path.exists(dir_out):
                raise ValueError(MSG_OUTPUT_KIND)
        return RunPaths(dir_audio, dir_out, only, results_csv)

    if only is not None:
        raise ValueError('--only names files inside an audio folder; '
                         'it cannot be combined with an audio file as input')

    path_audio = os.path.abspath(dir_audio)
    folder, name = os.path.split(path_audio)

    if dir_out is None or os.path.isdir(dir_out):
        return RunPaths(folder, dir_out, [name], None)
    if is_csv(dir_out):
        path_csv = os.path.abspath(dir_out)
        return RunPaths(folder, os.path.dirname(path_csv), [name], path_csv)
    if os.path.exists(dir_out):
        raise ValueError(MSG_OUTPUT_KIND)
    # Not there yet and not a .csv: a folder the run will create.
    return RunPaths(folder, dir_out, [name], None)
