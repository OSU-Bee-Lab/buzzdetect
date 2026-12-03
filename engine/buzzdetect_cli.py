import argparse
import json
import math
import multiprocessing
import os
import sys


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def _resolve_dir_out(dir_out, modelname):
    """Mirror Analyzer's default: model's output subdir when dir_out is unset."""
    from src import config as cfg
    if dir_out is not None:
        return dir_out
    return os.path.join(cfg.resolve_model_dir(modelname, must_exist=False), cfg.SUBDIR_OUTPUT)


def _resolve_classes_out(modelname, classes_out):
    """Expand the 'all' sentinel to the model's full class list (for manifest comparison)."""
    if classes_out != 'all':
        return classes_out
    from src import config as cfg
    config_path = os.path.join(cfg.resolve_model_dir(modelname, must_exist=False), 'config_model.json')
    with open(config_path) as f:
        return json.load(f)['classes']


def reconcile_with_manifest(modelname, dir_out, classes_out, precision, framehop_prop,
                            full_quality_decode=False, gain=1.0):
    """If the output folder already holds results from different settings, show the
    conflicts and offer to adopt the existing settings. Returns the (possibly
    overridden) (modelname, classes_out, precision, framehop_prop, full_quality_decode, gain).
    Exits on decline."""
    from src.pipeline.manifest import build_manifest, read_manifest, diff_manifests, KEYS_LEGACY

    existing = read_manifest(_resolve_dir_out(dir_out, modelname))
    if existing is None:
        return modelname, classes_out, precision, framehop_prop, full_quality_decode, gain

    resolved_classes = _resolve_classes_out(modelname, classes_out) if precision is None else classes_out
    candidate = build_manifest(modelname, framehop_prop, precision, resolved_classes,
                               full_quality_decode=full_quality_decode, gain=gain)
    conflicts = diff_manifests(existing, candidate)
    if not conflicts:
        return modelname, classes_out, precision, framehop_prop, full_quality_decode, gain

    print("The output folder already contains results from different settings:")
    for c in conflicts:
        print(f"  - {c}")

    resp = input("\nAdopt the existing settings and continue? [y/N]: ").strip().lower()
    if resp not in ('y', 'yes'):
        print("Exiting without analyzing.")
        sys.exit(0)

    quality = existing.get('full_quality_decode', KEYS_LEGACY['full_quality_decode'])
    gain = existing.get('gain', KEYS_LEGACY['gain'])
    if existing['output_mode'] == 'detections':
        return existing['modelname'], 'all', existing['precision'], existing['framehop_prop'], quality, gain
    return existing['modelname'], existing['classes_out'], None, existing['framehop_prop'], quality, gain


def main():
    # A standalone question about this machine rather than an analysis, so it's
    # answered before argparse gets to insist on --modelname. Prints one JSON
    # line naming the GPU execution providers that actually work here; see
    # probe_gpu in src/inference/onnx.py for why that can't be answered without
    # building a session.
    if '--probe_gpu' in sys.argv:
        from src.inference.onnx import probe_gpu
        print(json.dumps({'gpu_providers': probe_gpu()}), flush=True)
        return

    from src.pipeline.loglevels import loglevels
    verbosity_choices = list(loglevels.keys())

    parser = argparse.ArgumentParser(
        prog='buzzdetect.py',
        description='Analyze audio files using buzz detection machine learning models for bioacoustics',
        epilog='github.com/OSU-Bee-Lab/buzzdetect'
    )

    # Core analysis parameters
    parser.add_argument('--modelname',
                        help='Name of the model to use for analysis (corresponding to the directory name in the model directory)',
                        required=True, type=str)

    parser.add_argument('--classes_out',
                        help='List of strings corresponding to the names of neurons to output. If "all", outputs all classes. If specified, output values are raw neuron activations.',
                        required=False, default='all', type=str, nargs='*')

    parser.add_argument('--precision',
                        help='Float of the precision value of the model to use to call buzzes. If specified, output values are binary for the buzz class. Either precision or classes_out must be specified.',
                        required=False, default=None, type=float)

    # Processing parameters
    parser.add_argument('--framehop_prop',
                        help='Float specifying the overlap between frames; framehop_prop=1 creates contiguous frames; framehop_prop=0.5 creates frames that overlap by half their length',
                        required=False, default=1, type=float)

    parser.add_argument('--chunklength',
                        help='Length of audio chunks in seconds. Try different values to tune for your machine.',
                        required=False, default=200, type=float)

    # Worker configuration
    parser.add_argument('--analyzers_cpu',
                        help='Number of parallel CPU workers',
                        required=False, default=1, type=int)

    parser.add_argument('--analyzers_gpu',
                        help='Number of parallel GPU workers. If using GPU, you probably do not want any CPU analyzers.',
                        required=False, default=0, type=int)

    parser.add_argument('--n_streamers',
                        help='The number of simultaneous workers to read audio files. If unspecified, attempts to calculate a reasonable number of workers. If using GPU, you may need to significantly increase this number to keep the GPU fed.',
                        required=False, default=None, type=int)

    parser.add_argument('--stream_buffer_depth',
                        help='How many chunks should the streaming queue hold? If 1, only one streamer can enqueue at a time. Max RAM utilization will be (concurrent streamers + stream_buffer_depth) * chunklength.',
                        required=False, default=None, type=int)

    # Directory parameters
    parser.add_argument('--dir_audio',
                        help='Directory containing audio files to analyze, or a single audio file. Given a file, --dir_out may be a directory (the result is <dir_out>/<name>_buzzdetect.csv) or a .csv file to write the result to.',
                        required=False, default='./audio_in', type=str)

    parser.add_argument('--dir_out',
                        help='Output directory for analysis results, or a .csv file when --dir_audio is a single audio file. If unspecified, creates "output" subdirectory in model directory',
                        required=False, default=None, type=str)

    # Logging parameters
    parser.add_argument('--verbosity_print',
                        help='Level of verbosity for print statements to console',
                        required=False, default='PROGRESS', type=str,
                        choices=verbosity_choices)

    parser.add_argument('--verbosity_log',
                        help='Level of verbosity for logging to file',
                        required=False, default='DEBUG', type=str,
                        choices=verbosity_choices)

    parser.add_argument('--log_progress',
                        help='Whether or not to log progress statements to file. For long analyses with small chunks, this can result in log files megabytes in size.',
                        required=False, default=False, type=str2bool)

    parser.add_argument('--benchmark',
                        help='Write per-stage timings for every chunk, and a summary, to the log file.',
                        required=False, default=False, type=str2bool)

    parser.add_argument('--full_quality_decode',
                        help='Resample audio at full quality (soxr HQ) instead of the faster default (QQ). Results differ slightly; QQ is about 3x cheaper to resample.',
                        required=False, default=False, type=str2bool)

    parser.add_argument('--gain',
                        help='Multiplier applied to the audio before analysis, without changing the source files. 0.5 halves amplitude, 4 quadruples it. Must be > 0.',
                        required=False, default=1.0, type=float)

    parser.add_argument('--include_hidden_dirs',
                        help="Also search folders whose names start with '.' (hidden folders). Off by default.",
                        required=False, default=False, type=str2bool)

    parser.add_argument('--only',
                        help='Analyze just these files instead of every file in --dir_audio. Paths are relative to --dir_audio (or absolute, inside it), so results are named and placed as a whole-folder run would place them.',
                        required=False, default=None, type=str, nargs='+')

    parser.add_argument('--write_manifest',
                        help='Check and write buzzdetect_manifest.json in the output folder. Off, only results (and the log) are written, and nothing locks the folder to one set of settings. On by default.',
                        required=False, default=True, type=str2bool)

    parser.add_argument('--low_priority',
                        help='Run at a lower CPU priority (nice 10 on macOS/Linux, below normal on Windows), so other programs stay responsive while an analysis runs. Off by default.',
                        required=False, default=False, type=str2bool)

    args = parser.parse_args()
    if not math.isfinite(args.gain) or args.gain <= 0:
        parser.error('--gain must be a number > 0')

    # Before any worker exists: workers inherit the priority from this process.
    if args.low_priority:
        from src.pipeline.priority import lower_priority
        lower_priority()

    # First sign of life a host GUI gets. Everything before this point is
    # interpreter startup (several seconds for the frozen sidecar, which
    # unpacks itself first) and everything just after is the import of
    # onnxruntime, so without it the GUI has nothing to say for the
    # slowest stretch of a run's startup.
    from src.pipeline.progress_json import emit_progress
    emit_progress('stage', name='starting')

    from src.analyze import analyze
    from src.pipeline.single_file import resolve_run_paths

    # A single audio file in, maybe a .csv out: resolved here, before the
    # manifest check, which has to look in the folder the run will write to.
    try:
        paths = resolve_run_paths(args.dir_audio, args.dir_out, args.only)
    except ValueError as e:
        print(f'ERROR: {e}', file=sys.stderr, flush=True)
        emit_progress('error', message=str(e))
        sys.exit(2)

    # Handle classes_out: argparse with nargs='*' yields a list; collapse the "all" sentinel.
    classes_out = args.classes_out
    if isinstance(classes_out, list) and len(classes_out) == 1 and classes_out[0] == 'all':
        classes_out = 'all'
    elif isinstance(classes_out, str) and classes_out == 'all':
        classes_out = 'all'

    # Without a manifest there is nothing to reconcile with: the settings stand.
    settings = (args.modelname, classes_out, args.precision, args.framehop_prop,
                args.full_quality_decode, args.gain)
    if args.write_manifest:
        settings = reconcile_with_manifest(
            modelname=args.modelname,
            dir_out=paths.dir_out,
            classes_out=classes_out,
            precision=args.precision,
            framehop_prop=args.framehop_prop,
            full_quality_decode=args.full_quality_decode,
            gain=args.gain,
        )
    modelname, classes_out, precision, framehop_prop, full_quality_decode, gain = settings

    completed = analyze(
        modelname=modelname,
        classes_out=classes_out,
        precision=precision,
        framehop_prop=framehop_prop,
        chunklength=args.chunklength,
        analyzers_cpu=args.analyzers_cpu,
        analyzers_gpu=args.analyzers_gpu,
        n_streamers=args.n_streamers,
        stream_buffer_depth=args.stream_buffer_depth,
        dir_audio=paths.dir_audio,
        dir_out=paths.dir_out,
        verbosity_print=args.verbosity_print,
        verbosity_log=args.verbosity_log,
        log_progress=args.log_progress,
        benchmark=args.benchmark,
        full_quality_decode=full_quality_decode,
        gain=gain,
        include_hidden_dirs=args.include_hidden_dirs,
        only=paths.only,
        results_csv=paths.results_csv,
        write_manifest=args.write_manifest,
    )

    if not completed:
        sys.exit(1)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    multiprocessing.set_start_method("spawn", force=True)
    main()
