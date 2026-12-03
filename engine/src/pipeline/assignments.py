import os
from dataclasses import dataclass

import numpy as np
from src.stream.driver import AudioDriver

import src.config as cfg
from src.pipeline.loglevels import loglevels
from src.utils import build_ident


@dataclass
class AssignFile:
    path_audio: str
    dir_audio: str
    dir_results: str
    track: AudioDriver | None = None
    duration_audio: float | None = None
    chunklist: list[tuple[float, float]] | None = None
    # A result file chosen by name (single-file mode with a .csv output), in
    # place of the one named from the ident. The partial sits beside it.
    path_results: str | None = None

    def __post_init__(self):
        self.ident = build_ident(self.path_audio, self.dir_audio, tag=None)

        if self.path_results is None:
            self.path_results_base = self.dir_results + '/' + self.ident
            self.path_results_complete = self.path_results_base + cfg.SUFFIX_RESULT_COMPLETE
        else:
            self.path_results_base = os.path.splitext(self.path_results)[0]
            self.path_results_complete = self.path_results
        self.path_results_partial = self.path_results_base + cfg.SUFFIX_RESULT_PARTIAL

        self.extension_audio = os.path.splitext(self.path_audio)[1]

        self.shortpath_audio = self.ident + self.extension_audio
        self.shortpath_results_complete = (self.ident + cfg.SUFFIX_RESULT_COMPLETE
                                           if self.path_results is None
                                           else os.path.basename(self.path_results))

@dataclass
class AssignChunk:
    file: 'AssignFile'
    chunk: tuple[float, float] | None = None
    last_chunk: bool = False
    samples: np.ndarray = None
    # [n_frames, n_classes] from OnnxModel.predict
    results: np.ndarray = None
    # `samples` arrives zero-padded to the session length (the streamer does
    # that, so the analyzer doesn't); n_samples is how many of them are audio
    n_samples: int = None
    # set by the analyzer for the writer's progress report: which analyzer, and
    # the wall time since it finished its previous chunk
    analyzer: str = None
    analysis_s: float = None


@dataclass
class AssignLog:
    message: str
    level_str: str
    terminate: bool = False

    def __post_init__(self):
        self.level_int = loglevels[self.level_str]
