import math
import os

import src.config as cfg
from src.pipeline.loglevels import loglevels


class ArgValid:
    def __init__(self, valid, message):
        self.valid = valid
        self.message = message

def validate_modelname(modelname: str):
    modelname = str(modelname)

    try:
        model_dir = cfg.resolve_model_dir(modelname)
    except FileNotFoundError:
        return ArgValid(False, f'Model folder does not exist for model "{modelname}"')

    if not os.path.exists(os.path.join(model_dir, 'config_model.json')):
        return ArgValid(False, f'config_model.json does not exist for model "{modelname}"')

    return ArgValid(True, None)


def validate_classes_out(classes_out: list):
    if classes_out == 'all':
        return ArgValid(True, None)

    if classes_out.__class__ is not list:
        return ArgValid(False, 'must be a list')

    if any([i.__class__ is not str for i in classes_out]):
        return ArgValid(False, 'must be a list of strings')

    # An empty selection has no column to write; the desktop app blocks Start
    # on the same condition.
    if not classes_out:
        return ArgValid(False, 'at least one output class must be selected')

    return ArgValid(True, None)

def validate_precision(precision: float):
    if precision is None:
        return ArgValid(True, None)
    try:
        precision = float(precision)
    except (TypeError, ValueError):
        return ArgValid(False, "must be numeric")
    if not math.isfinite(precision):
        return ArgValid(False, "must be numeric")
    if precision <= 0:
        return ArgValid(False, "must be > 0")
    if precision < 0.9:
        return ArgValid(True, "analyses with precision < 0.9 are likely to be prone to false positives")
    if precision >= 1:
        return ArgValid(False, 'must be < 1')
    else:
        return ArgValid(True, None)

framehop_prop_warning =    ('Currently, analyses with framehop > 1 will produce valid results, '
        'but buzzdetect will interpret the resulting gaps as missing data.\n'
        f'Fully analyzed files will not be converted from {cfg.SUFFIX_RESULT_PARTIAL} '
        f'to {cfg.SUFFIX_RESULT_COMPLETE}.\n'
        f'Repeated analysis will attempt to fill gaps between frames.')

def validate_framehop(framehop_prop: float):
    try:
        framehop_prop = float(framehop_prop)
    except (TypeError, ValueError):
        return ArgValid(
            False,
            f"must be numeric"
        )
    if not math.isfinite(framehop_prop):
        return ArgValid(False, "must be numeric")
    if framehop_prop <= 0:
        return ArgValid(False, "must be > 0")

    if framehop_prop > 1:
        return ArgValid(True, framehop_prop_warning)
    else:
        return ArgValid(True, None)

def validate_chunklength(chunklength_s: float):
    if type(chunklength_s) is not int:
        try:
            chunklength_s = float(chunklength_s)
        except (TypeError, ValueError):
            return ArgValid(False, f"must be numeric")

    if not math.isfinite(chunklength_s):
        return ArgValid(False, f"must be numeric")

    if chunklength_s <= 0:
        return ArgValid(False, "must be > 0")

    return ArgValid(True, None)

def validate_int(value: int, none_ok: bool, value_min: int = None, value_max: int = None):
    if value is None:
        if none_ok:
            return ArgValid(True, None)
        else:
            return ArgValid(False, "cannot be None")

    if type(value) is not int:
        # Via float, so a fractional value is refused rather than truncated:
        # int('3.7') raises but int(3.7) quietly answers 3, and a worker count
        # the user has to be told about is better than one silently changed.
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            return ArgValid(False, "must be an integer")

        if not math.isfinite(as_float):
            return ArgValid(False, "must be an integer")

        if as_float != int(as_float):
            return ArgValid(False, "must be an integer")

        value = int(as_float)

    if value_min is not None and value < value_min:
        return ArgValid(False, f"must be >= {value_min}")

    if value_max is not None and value > value_max:
        return ArgValid(False, f"must be <= {value_max}")

    return ArgValid(True, None)

def validate_analyzers_cpu(analyzers_cpu: int):
    return validate_int(
        value=analyzers_cpu,
        value_min=0,
        none_ok=False
    )

def validate_analyzer_gpu(analyzer_gpu: bool):
    return validate_int(
        value=analyzer_gpu,
        value_min=0,
        none_ok=False,
        value_max=1
    )

def validate_n_streamers(n_streamers: int):
    return validate_int(
        value=n_streamers,
        value_min=0,
        none_ok=True
    )


def validate_stream_buffer_depth(stream_buffer_depth: int):
    return validate_int(
        value=stream_buffer_depth,
        value_min=0,
        none_ok=True
    )

def validate_dir_audio(dir_audio: str):
    if not os.path.exists(dir_audio):
        return ArgValid(False, f'folder does not exist: {dir_audio!r}')
    return ArgValid(True, None)

def validate_dir_out(dir_out: str):
    if not os.path.exists(dir_out):
        return ArgValid(True, f'Output folder does not exist; it will be created upon analysis')
    return ArgValid(True, None)

def validate_verbosity(verbosity_str: str):
    if verbosity_str not in loglevels.keys():
        return ArgValid(False, f'must be one of: {', '.join(loglevels.keys())}')
    return ArgValid(True, None)

def validate_log_progress(log_progress: bool):
    return validate_int(
        value=log_progress,
        none_ok=False,
        value_max=1,
    )

def validate_benchmark(benchmark: bool):
    return validate_int(
        value=benchmark,
        none_ok=False,
        value_max=1,
    )

def validate_full_quality_decode(full_quality_decode: bool):
    return validate_int(
        value=full_quality_decode,
        none_ok=False,
        value_max=1,
    )

def validate_include_hidden_dirs(include_hidden_dirs: bool):
    return validate_int(
        value=include_hidden_dirs,
        none_ok=False,
        value_max=1,
    )

def validate_only(only: list):
    if only is None:
        return ArgValid(True, None)
    if isinstance(only, str) or not isinstance(only, (list, tuple)) or not only:
        return ArgValid(False, "must be a non-empty list of paths")
    if not all(isinstance(p, str) and p for p in only):
        return ArgValid(False, "must be a list of paths")
    return ArgValid(True, None)

def validate_results_csv(results_csv: str):
    if results_csv is None:
        return ArgValid(True, None)
    if not isinstance(results_csv, str) or not results_csv.lower().endswith('.csv'):
        return ArgValid(False, "must be a path ending in .csv")
    return ArgValid(True, None)

def validate_write_manifest(write_manifest: bool):
    return validate_int(
        value=write_manifest,
        none_ok=False,
        value_max=1,
    )

def validate_gain(gain: float):
    try:
        gain = float(gain)
    except (TypeError, ValueError):
        return ArgValid(False, "must be numeric")
    if not math.isfinite(gain):
        return ArgValid(False, "must be numeric")
    if gain <= 0:
        return ArgValid(False, "must be > 0")
    return ArgValid(True, None)

validate_map = {
    'modelname': validate_modelname,
    'classes_out': validate_classes_out,
    'precision': validate_precision,
    'framehop_prop': validate_framehop,
    'chunklength': validate_chunklength,
    'analyzers_cpu': validate_analyzers_cpu,
    'analyzers_gpu': validate_analyzer_gpu,
    'n_streamers': validate_n_streamers,
    'stream_buffer_depth': validate_stream_buffer_depth,
    'dir_audio': validate_dir_audio,
    'dir_out': validate_dir_out,
    'verbosity_print': validate_verbosity,
    'verbosity_log': validate_verbosity,
    'log_progress': validate_log_progress,
    'benchmark': validate_benchmark,
    'full_quality_decode': validate_full_quality_decode,
    'gain': validate_gain,
    'include_hidden_dirs': validate_include_hidden_dirs,
    'only': validate_only,
    'results_csv': validate_results_csv,
    'write_manifest': validate_write_manifest,
}