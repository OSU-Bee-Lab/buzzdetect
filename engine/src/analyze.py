import multiprocessing
import threading
import traceback

from src.inference.models import load_model
from src.inference.worker import WorkerInferer
from src.pipeline.logger import WorkerLogger
from src.stream.worker import WorkerStreamer
from src.utils import Timer
from src.write.thresholds import calculate_threshold
from src.write.worker import WorkerWriter
import os
from src.stream.audio import driver_map

from src import config as cfg
from src.pipeline.assignments import AssignFile, AssignLog
from src.pipeline.coordination import Coordinator, ExitSignal
from src.pipeline.manifest import build_manifest, check_or_write_manifest
from src.pipeline.interrupt import install as install_stop
from src.pipeline.progress_json import emit_progress
from src.pipeline.single_file import resolve_run_paths
from src.utils import get_ext, search_dir

def _file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def dtype_conflict(inference_dtype, analyzers_cpu):
    """The refusal message for a run that would mix number formats, else None."""
    if inference_dtype == 'fp16' and analyzers_cpu > 0:
        return (
            'Reduced precision (fp16) is on and this run has both GPU and CPU '
            'analyzers. CPU analyzers always run at full precision (fp32), so '
            'the results would mix two precisions that differ by about 0.02. '
            'Set CPU analyzers to 0, or turn off reduced precision.'
        )
    return None


def run_worker(workerclass, **kwargs):
    """Run one worker to completion, and end the analysis if it can't.

    A worker that raises used to take only its own thread with it: the
    traceback printed, the thread ended, and everyone else blocked forever on a
    queue nobody was draining any more -- an analysis that looked alive and
    made no progress until it was killed. The failure that prompted this was a
    GPU analyzer dying on its first chunk (a mismatched cuDNN install), but any
    worker dying leaves the same shape of deadlock, so the handling belongs
    here rather than in one worker.

    Construction is inside the try for the same reason: WorkerInferer builds
    its inference session in run(), but a model plugin can fail in __init__.
    """
    name = getattr(workerclass, '__name__', str(workerclass))
    try:
        worker = workerclass(**kwargs)
        worker()
    except BaseException as e:
        # BaseException, not Exception: SystemExit and friends end a thread
        # silently, which is exactly the deadlock this exists to prevent. The
        # analysis is ending either way, so there is nothing here to re-raise
        # into -- a worker thread has no caller to propagate to.
        traceback.print_exc()
        message = f'{name} failed and the analysis cannot continue ({type(e).__name__}: {e})'
        coordinator = kwargs.get('coordinator')
        if coordinator is not None:
            coordinator.q_earlyexit.put((message, 'failed'))
        emit_progress('error', message=message)
        return
    print(f"DEBUG, run_worker: {worker.__class__.__name__} finished.")


class Analyzer:
    """Audio analysis orchestrator."""
    def __init__(
            self,
            modelname: str,
            classes_out: list = None,
            precision: float = None,
            framehop_prop: float = 1,
            chunklength: float = 200,
            dir_audio: str = cfg.DIR_AUDIO,
            dir_out: str = None,
            verbosity_print: str = 'INFO',
            verbosity_log: str = 'DEBUG',
            log_progress: bool = False,
            benchmark: bool = False,
            full_quality_decode: bool = False,
            gain: float = 1.0,
            include_hidden_dirs: bool = False,
            only: list = None,
            results_csv: str = None,
            write_manifest: bool = True,
            coordinator: Coordinator = None,
    ):
        """Initialize the analyzer with configuration parameters.

        Parameters
        ----------
        modelname : str
            Name of the model to use for analysis
        classes_out : list, optional
            List of class names to output, by default None
        precision : float, optional
            Precision value for calling detections, by default None
        framehop_prop : float, optional
            The distance between the start of two frames, as a proportion of the frame's length (1=contiguous frames, 0.5=50% overlapping frames), by default 1.
        chunklength : float, optional
            The length of analysis chunks in seconds, by default 200
        dir_audio : str, optional
            Input audio directory, by default the audio directory specified in config.py
        dir_out : str, optional
            Output directory, by default None
             If left to none, results are written to the model's "output" subdirectory
        verbosity_print : str, optional
            Level of information to be written to the console output (does not affect log files)
            By default 'INFO'
        """
        self.modelname = modelname
        self.framehop_prop = framehop_prop
        self.dir_audio = dir_audio
        self.dir_out = dir_out
        self.verbosity_print = verbosity_print
        self.verbosity_log = verbosity_log
        self.log_progress = log_progress
        self.benchmark = benchmark
        self.full_quality_decode = full_quality_decode
        self.gain = gain
        self.include_hidden_dirs = include_hidden_dirs
        self.only = only
        self.results_csv = results_csv
        self.write_manifest = write_manifest
        if results_csv is not None and (only is None or len(only) != 1):
            raise ValueError('results_csv names the result of one file, so only must name exactly one')

        self.coordinator = coordinator

        self.model = load_model(
            modelname=modelname,
            framehop_prop=framehop_prop,
            initialize=False
        )

        self.precision = precision
        self.chunklength = self._setup_chunklength(chunklength)
        self.classes_out = self._setup_classes_out(classes_out)
        self.threshold = self._setup_threshold(precision)

        # Decided once, here, rather than by each worker as it builds its
        # session: the manifest records it before any worker starts.
        self.inference_dtype = self.model.run_dtype(self.coordinator.analyzers_gpu)

        self.timer_total = Timer()

        if self.dir_out is None:
            self.dir_out = os.path.join(self.model.model_dir, cfg.SUBDIR_OUTPUT)

        self.a_stream_list = []

        self.stop = None
        self.thread_logger = None
        self.thread_writer = None
        self.threads_streamers = []
        self.threads_analyzers = []

    def _log_debug(self, msg):
        self.coordinator.q_log.put(AssignLog(message=msg, level_str='DEBUG'))
        print(f'DEBUG, ANALYZER: {msg}')

    def _setup_chunklength(self, chunklength):
        # Round chunklength to nearest frame for seamless processing
        chunklength = round(
            chunklength / self.model.framelength_s
        ) * self.model.framelength_s
        chunklength = round(chunklength, self.model.digits_time)
        if chunklength < self.model.framelength_s:
            chunklength = self.model.framelength_s

        return chunklength

    # Setup methods
    #
    def _setup_classes_out(self, classes_out):
        if classes_out == 'all':
            return self.model.config['classes']
        else:
            return classes_out

    def _setup_threshold(self, precision):
        if precision is None:
            return None
        else:
            return calculate_threshold(self.modelname, precision)

    def _launch_logger(self):
        """Start the logging process."""
        path_log = os.path.join(
            self.dir_out,
            f"{self.timer_total.time_start.strftime('%Y-%m-%d_%H%M%S')}.log"
        )
        os.makedirs(os.path.dirname(path_log), exist_ok=True)

        self.thread_logger = threading.Thread(
            target=run_worker,
            name='logger_proc',
            daemon=True,
            kwargs={
                'workerclass': WorkerLogger,
                'path_log': path_log,
                'verbosity_print': self.verbosity_print,
                'verbosity_log': self.verbosity_log,
                'log_progress': self.log_progress,
                'benchmark': self.benchmark,
                'coordinator': self.coordinator,
            }
        )
        self.thread_logger.start()

        if self.framehop_prop > 1:
            msg = (
                'Currently, analyses with framehop > 1 will produce valid results, '
                'but buzzdetect will interpret the resulting gaps as missing data.\n'
                f'Fully analyzed files will not be converted from {cfg.SUFFIX_RESULT_PARTIAL} '
                f'to {cfg.SUFFIX_RESULT_COMPLETE}.\n'
                f'Repeated analysis will attempt to fill gaps between frames.'
            )
            self.coordinator.q_log.put(AssignLog(message=msg, level_str='WARNING'))

    # Process launching
    #
    def _log_startup(self):
        msg = (
            f'Model: {self.modelname}\n'
            f'Frame hop: {self.framehop_prop}\n'
            f'Threshold: {self.threshold}\n'
            f'Output classes: {", ".join(self.classes_out)}\n'
            f'Input directory: {self.dir_audio}\n'
            f'Output directory: {self.dir_out}\n'
            f'CPU analyzers: {self.coordinator.analyzers_cpu}\n'
            f'GPU analyzers: {self.coordinator.analyzers_gpu}\n'
            f'Inference precision: {self.inference_dtype}\n'
            f'Chunk length: {self.chunklength}s\n'
            f'Streamers: {self.coordinator.streamers_total}\n'
            f'Queue depth: {self.coordinator.queue_depth}\n'
        )

        self.coordinator.q_log.put(AssignLog(message=msg, level_str='INFO'))

    def _launch_streamers(self):
        """Launch streamer workers (threads or processes based on mode)."""
        for s in range(self.coordinator.streamers_total):
            streamer = threading.Thread(
                target=run_worker,
                name=f'streamer_{s}',
                daemon=True,
                kwargs={
                    'workerclass': WorkerStreamer,
                    'id_streamer': s,
                    'model': self.model,
                    'chunklength': self.chunklength,
                    'coordinator': self.coordinator,
                    'full_quality_decode': self.full_quality_decode,
                    'gain': self.gain,
                }
            )
            self.threads_streamers.append(streamer)
            self.threads_streamers[-1].start()

    def _launch_writer(self):
        """Launch the writer process."""
        self.thread_writer = threading.Thread(
            target=run_worker,
            name='writer_proc',
            daemon=True,
            kwargs={
                'workerclass': WorkerWriter,
                'classes_out': self.classes_out,
                'threshold': self.threshold,
                'classes': self.model.config['classes'],
                'framehop_s': self.model.framehop_s,
                'digits_time': self.model.digits_time,
                'dir_audio': self.dir_audio,
                'dir_out': self.dir_out,
                'digits_results': self.model.config['digits_results'],
                'coordinator': self.coordinator

            }
        )
        self.thread_writer.start()


    def _launch_analyzers(self):
        for a in range(self.coordinator.analyzers_cpu):
            analyzer = threading.Thread(
                target=run_worker,
                name=f"analyzer_cpu_{a}",
                daemon=True,
                kwargs={
                    'workerclass': WorkerInferer,
                    'id_analyzer': f'cpu {a}',
                    'processor': 'CPU',
                    'modelname': self.modelname,
                    'framehop_prop': self.framehop_prop,
                    'chunklength': self.chunklength,
                    'coordinator': self.coordinator,
                }
            )

            self.threads_analyzers.append(analyzer)

        for a in range(self.coordinator.analyzers_gpu):
            analyzer = threading.Thread(
                target=run_worker,
                name=f"analyzer_gpu_{a}",
                daemon=True,
                kwargs={
                    'workerclass': WorkerInferer,
                    'id_analyzer': f'gpu {a}',
                    'processor': 'GPU',
                    'modelname': self.modelname,
                    'framehop_prop': self.framehop_prop,
                    'chunklength': self.chunklength,
                    'coordinator': self.coordinator,
                }
            )

            self.threads_analyzers.append(analyzer)

        for t in self.threads_analyzers:
            t.start()


    def _check_dtype(self):
        """Refuse a run that would compute results in two number formats.

        A GPU worker given the model's fp16 graph shifts activations by ~2e-2;
        a CPU worker always runs fp32. Chunks go to whichever worker is free,
        so a run with both would scatter the two through one set of results.
        Returns False (and ends the analysis) if that is what was asked for.
        """
        msg = dtype_conflict(self.inference_dtype, self.coordinator.analyzers_cpu)
        if msg is not None:
            self.coordinator.exit_analysis(
                ExitSignal(message=msg, level='ERROR', end_reason='settings conflict')
            )
            return False
        return True

    def _check_manifest(self):
        """Guard against writing schema-incompatible results into an existing
        output folder (e.g. resuming with a different neuron set). Returns False
        if the run conflicts with the folder's existing manifest.

        With write_manifest off there is neither check nor manifest: the host
        has asked for results alone (a viewer analyzing one file beside the
        audio, say), and owns keeping its own runs consistent."""
        if not self.write_manifest:
            return True
        manifest = build_manifest(
            modelname=self.modelname,
            framehop_prop=self.framehop_prop,
            precision=self.precision,
            classes_out=self.classes_out,
            full_quality_decode=self.full_quality_decode,
            gain=self.gain,
            inference_dtype=self.inference_dtype,
            framelength_s=self.model.framelength_s,
            thresholds=self.model.config.get('thresholds'),
            dir_audio=self.dir_audio,
            dir_out=self.dir_out,
        )
        ok, msg = check_or_write_manifest(self.dir_out, manifest)
        if not ok:
            self.coordinator.exit_analysis(
                ExitSignal(message=msg, level='ERROR', end_reason='manifest mismatch')
            )
        return ok

    def _only_paths(self):
        """The files named by `only`, in place of walking dir_audio.

        Each is joined onto dir_audio exactly as the walk would have built it,
        so build_ident -- which strips dir_audio literally -- gives the same
        ident, and the result lands where a whole-folder run would put it. A
        name that is outside dir_audio, missing, or not a format we read is
        reported and left out; what remains is handled like any walked file.
        """
        for name in self.only:
            rel = os.path.relpath(os.path.join(self.dir_audio, name), self.dir_audio)
            if rel == os.curdir or rel == os.pardir or rel.startswith(os.pardir + os.sep):
                msg = f'Skipping {name}: it is not inside the audio folder {self.dir_audio}.'
            elif get_ext(rel) not in driver_map:
                msg = f'Skipping {rel}: not a supported audio format.'
            elif not os.path.isfile(os.path.join(self.dir_audio, rel)):
                msg = f'Skipping {rel}: no such file in {self.dir_audio}.'
            else:
                yield os.path.join(self.dir_audio, rel)
                continue
            self.coordinator.q_log.put(AssignLog(msg, 'WARNING'))

    def queue_assignments(self):
        assignments = []
        # search_dir is a generator: each match is reported as soon as it's
        # found, so a UI watching for 'manifest' events can populate its file
        # list while the walk is still going, rather than waiting for the
        # entire (possibly large, possibly network-mounted) tree to finish
        # being walked before showing anything.
        def warn_broken(path):
            msg = f'Skipping {os.path.relpath(path, self.dir_audio)}: it is a symlink whose target does not exist.'
            self.coordinator.q_log.put(AssignLog(msg, 'WARNING'))

        if self.only is None:
            paths = search_dir(self.dir_audio, extensions=list(driver_map.keys()), on_broken_link=warn_broken,
                               include_hidden_dirs=self.include_hidden_dirs)
        else:
            paths = self._only_paths()

        for p in paths:
            a_file = AssignFile(path_audio=p, dir_audio=self.dir_audio, dir_results=self.dir_out,
                                path_results=self.results_csv)
            assignments.append(a_file)
            # Byte size lets a UI weight files it has no duration for yet
            # (still queued, or skipped without ever being opened). One stat
            # per file is cheap; actually opening each file to read a real
            # duration would delay the start of analysis by minutes on a large
            # network-mounted tree, and wouldn't be reliable for mp3 anyway.
            emit_progress('manifest', paths=[a_file.shortpath_audio], bytes=[_file_size(p)])

        emit_progress('manifest_done', count=len(assignments))

        if not assignments:
            self.coordinator.exit_analysis(
                ExitSignal(
                    message=(f"Exiting analysis: no compatible audio files found in raw directory {self.dir_audio}.\n"
                            f"audio format must be one of: \n{', '.join(driver_map.keys())}"),
                    level='WARNING',
                    end_reason='no files'
                )
            )

            return False

        # check for conflicting idents; i.e., two files have identical names but different extensions
        # causes results to be written to the same file.
        idents = [f.ident for f in assignments]

        idents_conflicting = {ident for ident in idents if idents.count(ident) > 1}

        for ident_conflicting in idents_conflicting:
            paths_conflicting = [f.shortpath_audio for f in assignments if f.ident == ident_conflicting]
            msg = (f'The following files have conflicting names and will be skipped:\n'
                   f'{', '.join(paths_conflicting)}\n'
                   f'These files must be renamed before they can be analyzed.')
            self.coordinator.q_log.put(AssignLog(msg, 'WARNING'))

        assignments_unfinished = []
        for a in assignments:
            # drop all conflicts
            if a.ident in idents_conflicting:
                emit_progress('file_skip', path=a.shortpath_audio, reason='name_conflict')
                continue

            # drop already finished (cleaner/faster exit)
            if os.path.exists(a.path_results_complete):
                emit_progress('file_skip', path=a.shortpath_audio, reason='already_analyzed')
            else:
                assignments_unfinished.append(a)

        if not assignments_unfinished:
            self.coordinator.exit_analysis(
                ExitSignal(
                    message=f"All files in {self.dir_audio} are fully analyzed; exiting analysis",
                    level='INFO',
                    end_reason='fully analyzed'
                )
            )
            return False

        for a_file in assignments_unfinished:
            self.coordinator.files_queued.add(a_file.ident)
            self.coordinator.q_stream.put(a_file)
        return True

    _END_STATUS = {
        'completed': 'Analysis finished normally.',
        'interrupted': 'Analysis was stopped before finishing.',
        'failed': 'Analysis failed: a worker crashed.',
    }

    def _summary(self) -> str:
        c = self.coordinator
        n_done = len(c.files_complete)
        n_partial = len(c.files_touched - c.files_complete)
        n_unstarted = len(c.files_queued - c.files_touched)

        counts = [f'{n} files {label}' for n, label in
                  ((n_done, 'analyzed'), (n_partial, 'partly analyzed'), (n_unstarted, 'not yet started'))
                  if n > 0]

        elapsed = self.timer_total.get_total()
        lines = ['']
        if counts:
            lines.append('; '.join(counts))
        rate = f' (rate: {c.audio_seconds / elapsed:.1f})' if elapsed > 0 else ''
        lines.append(f'{c.audio_seconds:,.1f}s of audio analyzed in {elapsed:,.1f}s{rate}')
        lines.append(self._END_STATUS.get(c.end_reason, f'Analysis ended: {c.end_reason}.'))
        if c.bench.enabled:
            lines.append(c.bench.summary())
        return '\n'.join(lines)

    def run(self) -> bool:
        """Execute the complete analysis workflow. Returns False only if a
        worker died and the analysis could not continue -- a manifest
        mismatch, an empty input folder, or a user-requested stop are all
        ordinary, expected outcomes and still return True."""
        self._log_startup()
        self._launch_logger()
        # From here on a Ctrl-C, or a host's stop request, goes through the
        # coordinator's early-exit path instead of felling the process.
        self.stop = install_stop(self.coordinator)
        # The walk below, and the manifest check before it, can take a while on
        # a large or network-mounted audio directory. Say so rather than
        # leaving a host GUI on 'starting'.
        emit_progress('stage', name='scanning')

        if not self._check_dtype() or not self._check_manifest():
            self.coordinator.q_log.put(AssignLog(message='', level_str='INFO', terminate=True))
            self.thread_logger.join()
            return True

        if not self.queue_assignments():
            self.coordinator.q_log.put(AssignLog(message='', level_str='INFO', terminate=True))
            self.thread_logger.join()
            return True

        # Stopped during the scan, before there are any workers for the
        # coordinator's early exit to wind down.
        if self.stop.requested.is_set():
            self.coordinator.q_log.put(AssignLog(
                message='Analysis stopped by user', level_str='WARNING'))
            self.coordinator.q_log.put(AssignLog(message='', level_str='INFO', terminate=True))
            self.thread_logger.join()
            return True

        # queue termination sentinels
        for _ in range(self.coordinator.streamers_total):
            self.coordinator.q_stream.put('exit')

        # Each analyzer builds its own inference session as it starts, which
        # is the last slow step before the first chunk lands: a cold CoreML or
        # CUDA session can take tens of seconds. WorkerInferer moves the stage
        # on to 'analyzing' once one is ready.
        emit_progress('stage', name='loading')
        self._launch_writer()
        self._launch_streamers()
        self._launch_analyzers()

        self.coordinator.wait_for_exit(
            threads_streamers=self.threads_streamers,
            threads_analyzers=self.threads_analyzers,
            thread_writer=self.thread_writer
        )


        self.timer_total.stop()
        self.coordinator.q_log.put(AssignLog(message=self._summary(), level_str='INFO', terminate=False))

        self.coordinator.q_log.put(AssignLog(message='', level_str='INFO', terminate=True))
        self.thread_logger.join()
        return self.coordinator.end_reason != 'failed'


def analyze(
        modelname: str,
        classes_out: list = 'all',
        precision: float = None,
        framehop_prop: float = 1,
        chunklength: float = 200,
        analyzers_cpu: int = 1,
        analyzers_gpu: int = 0,
        n_streamers: int = None,
        stream_buffer_depth: int = None,
        dir_audio: str = cfg.DIR_AUDIO,
        dir_out: str = None,
        verbosity_print: str = 'PROGRESS',
        verbosity_log: str = 'DEBUG',
        log_progress: bool = False,
        benchmark: bool = False,
        full_quality_decode: bool = False,
        gain: float = 1.0,
        include_hidden_dirs: bool = False,
        only: list = None,
        results_csv: str = None,
        write_manifest: bool = True,
        q_gui: multiprocessing.Queue = None,
        event_stopanalysis: multiprocessing.Event = None,
):
    """Analyze audio files using a buzz detection model.

    Parameters
    ----------
    modelname : str
        Name of the model to use for analysis (corresponding to the directory name in the model directory)
    classes_out : list, optional
        List of strings corresponding to the names of neurons to output, by default None
        If neurons_out is specified, output values are raw neuron activations.
        Either neurons_out or precision must be specified.
    precision : float, optional
        Float of the precision value of the model to use to call buzzes
        If precision is specified, output values are binary for the buzz class.
        Calling of non-buzz events is not currently supported; if you would like
        to work with non-buzz events (e.g., rain), specify neurons_out instead.
        Either precision or neurons_out must be specified.
    framehop_prop : float, optional
        Float specifying the overlap between frames; framehop_prop=1 creates contiguous frames;
        framehop_prop=0.5 creates frames that overlap by half their length, by default 1.
    chunklength : float, optional
        Length of audio chunks in seconds, by default 200. Try different values to tune for your machine.
    analyzers_cpu : int, optional
        Number of parallel CPU workers, by default 1
    analyzer_gpu : bool, optional
        Whether to launch a GPU worker for analysis, by default False
    n_streamers : int, optional
        The number of simultaneous workers to read audio files, by default None
        If None, attempts to calculate a reasonable number of workers. If you're using GPU,
        you may need to significantly increase this number to keep the GPU fed.
    stream_buffer_depth : int, optional
        How many chunks should the streaming queue hold? If 1, only one streamer can enqueue at a time.
        Max RAM utilizaiton will be (concurrent streamers + stream_buffer_depth) * chunklength, since
        each streamer will hold 1 chunk while waiting to enqueue.
    dir_audio : str, optional
        Directory containing audio files to analyze, by default DIR_AUDIO (see config.py)
        May instead be a single audio file (see src/pipeline/single_file.py).
    dir_out : str, optional
        Output directory for analysis results, by default None
        If None, creates 'output' subdirectory in model directory
        With a single audio file as input this may also be a .csv path, which is
        then the result file.
    verbosity_print : str, optional
        Level of verbosity for print statements to console (INFO, DEBUG, WARNING, ERROR), by default 'PROGRESS')
    verbosity_log : str, optional
        Level of verbosity for logging to file (INFO, DEBUG, WARNING, ERROR), by default 'DEBUG'
    log_progress : bool, optional
        Whether or not to log progress statements to file, by default False
        For long analyses with small chunks, this can result in log files megabytes in size.
    benchmark : bool, optional
        Whether to write per-stage timings for every chunk, and a summary, to the log file
        (level BENCHMARK), by default False. Adds a few lines per chunk.
    full_quality_decode : bool, optional
        Resample audio to the model's rate at soxr's HQ setting instead of the default QQ,
        by default False. QQ is about three times cheaper and adequate for detection; results
        differ slightly between the two.
    gain : float, optional
        Multiplier applied to the audio before it reaches the model, by default 1 (unchanged).
        0.5 halves amplitude, 4 quadruples it. Applied on the fly; source files are untouched.
    include_hidden_dirs : bool, optional
        Also search folders whose names start with '.', by default False.
    only : list of str, optional
        Analyze just these files instead of every file in dir_audio, by default None.
        Paths are relative to dir_audio (or absolute, inside it), so results are named
        and placed exactly as a whole-folder run would name and place them.
    results_csv : str, optional
        The result file for a one-file run (only names one file), in place of the
        name built from its ident. Usually set by resolving a .csv dir_out.
    write_manifest : bool, optional
        Check and write buzzdetect_manifest.json in the output folder, by default
        True. Off, the run writes only results (and its log): nothing locks the
        folder, and nothing stops a resumed file mixing settings.
    q_gui : multiprocessing.Queue, optional
        Queue for passing log messages to GUI, by default None
    event_stopanalysis : multiprocessing.Event, optional
        Event for killing analysis, by default None
        If set, allows external stopping of analysis

    Returns
    -------
    bool
        False only if a worker died and the analysis could not continue.
        A manifest mismatch, an empty input folder and a user-requested
        stop are all ordinary outcomes and still return True.
        Results are written to output directory as files regardless.

    Notes
    -----
    This function processes audio files in parallel using multiple CPU cores
    and optionally GPU. It uses a neural network model to classify sounds
    in the audio files. Results are saved as separate files for each
    analyzed audio chunk.
    """

    paths = resolve_run_paths(dir_audio, dir_out, only, results_csv)

    coordinator = Coordinator(
        analyzers_cpu=analyzers_cpu,
        analyzers_gpu=analyzers_gpu,
        streamers_total=n_streamers,
        depth=stream_buffer_depth,
        q_gui=q_gui,
        event_analysisdone=event_stopanalysis,
        benchmark=benchmark,
    )

    analyzer = Analyzer(
        modelname=modelname,
        classes_out=classes_out,
        precision=precision,
        framehop_prop=framehop_prop,
        chunklength=chunklength,
        dir_audio=paths.dir_audio,
        dir_out=paths.dir_out,
        verbosity_print=verbosity_print,
        verbosity_log=verbosity_log,
        log_progress=log_progress,
        benchmark=benchmark,
        full_quality_decode=full_quality_decode,
        gain=gain,
        include_hidden_dirs=include_hidden_dirs,
        only=paths.only,
        results_csv=paths.results_csv,
        write_manifest=write_manifest,
        coordinator=coordinator
    )

    return analyzer.run()
