"""src/stream/worker.py: a file the streamer cannot open or measure is skipped.

On Windows, libsndfile reports a long mp3 as 2^63 - 1 frames long, and the
streamer used to believe it: chunking that length tried to allocate ~10^12
chunk starts and the whole analysis died with a MemoryError. The driver now
refuses such files itself; this is the streamer's own guard behind it.
"""

import os
import queue
import threading
import unittest
from unittest import mock

import tests._context as ctx

from src.stream import worker

SF_COUNT_MAX = 0x7FFFFFFFFFFFFFFF


class _Coordinator:
    def __init__(self):
        self.event_exitanalysis = threading.Event()
        self.q_log = queue.Queue()


class _File:
    def __init__(self, path):
        self.path_audio = path
        self.shortpath_audio = os.path.basename(path)
        self.path_results_complete = path + '.does-not-exist_buzzdetect.csv'
        self.path_results_partial = path + '.does-not-exist_buzzdetect_partial.csv'
        self.track = None
        self.duration_audio = None
        self.chunklist = None


class _Track:
    def __init__(self, frames):
        self.frames = frames
        self.samplerate = 44100
        self.channels = 1

    def close(self):
        pass


class TestRefusal(unittest.TestCase):
    def setUp(self):
        self.streamer = object.__new__(worker.WorkerStreamer)
        self.streamer.coordinator = _Coordinator()
        self.streamer.id_streamer = 0
        self.streamer.chunklength = 199.68
        self.streamer.framelength_s = 0.96
        self.file = _File(os.path.join(ctx.DIR_FIXTURES, 'truncating.mp3'))
        self.events = []
        patcher = mock.patch.object(worker, 'emit_progress',
                                    lambda event, **kw: self.events.append((event, kw)))
        patcher.start()
        self.addCleanup(patcher.stop)

    def logs(self):
        out = []
        while not self.streamer.coordinator.q_log.empty():
            out.append(self.streamer.coordinator.q_log.get())
        return out

    def chunk(self, build_track):
        with mock.patch.object(worker, 'build_track', build_track):
            self.streamer._chunk_file(self.file)

    def assert_refused(self):
        self.assertEqual(self.file.chunklist, [])
        self.assertIn(('file_skip', {'path': 'truncating.mp3', 'reason': 'unreadable'}),
                      self.events)
        self.assertTrue(any(log.level_str == 'ERROR' for log in self.logs()))

    def test_a_length_of_2_63_is_refused_not_chunked(self):
        self.chunk(lambda path: _Track(SF_COUNT_MAX))
        self.assert_refused()

    def test_a_driver_that_cannot_open_the_file_is_refused(self):
        def fails(path):
            raise OSError('cannot read it')
        self.chunk(fails)
        self.assert_refused()

    def test_a_negative_length_is_refused(self):
        self.chunk(lambda path: _Track(-1))
        self.assert_refused()

    def test_an_empty_file_is_not_called_unreadable(self):
        self.chunk(lambda path: _Track(0))
        self.assertNotIn('unreadable', [kw.get('reason') for _, kw in self.events])

    def test_an_ordinary_length_is_chunked(self):
        self.chunk(lambda path: _Track(47 * 3600 * 44100))
        self.assertEqual(len(self.file.chunklist), -(-47 * 3600 // 199.68))
        self.assertEqual(self.events[-1][0], 'file_start')


if __name__ == '__main__':
    unittest.main()
