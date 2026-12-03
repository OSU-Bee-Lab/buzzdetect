"""End-to-end: buzzdetect_cli.py over a small audio folder.

The engine is a subprocess with a stdout protocol, which is exactly how the
desktop app uses it, so these tests drive it the same way -- run it, read the
BDPROGRESS lines, look at what landed on disk. Everything here is a real
analysis; the fixtures are seconds long, so a whole run costs well under a
second.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import soundfile as sf

import tests._context as ctx  # noqa: F401

import src.config as cfg
from src.pipeline.manifest import FNAME_MANIFEST, read_manifest
from src.pipeline.progress_json import MARKER

MODEL = 'model_general_v3'
FRAMELENGTH = 0.96


def read(path):
    with open(path) as f:
        return f.read()


class Run:
    """One engine invocation and everything it said."""

    def __init__(self, completed):
        self.returncode = completed.returncode
        self.stdout = completed.stdout
        self.stderr = completed.stderr
        self.events = [json.loads(line[len(MARKER):])
                       for line in completed.stdout.splitlines()
                       if line.startswith(MARKER)]

    def of(self, event):
        return [e for e in self.events if e['event'] == event]

    def stages(self):
        return [e['name'] for e in self.of('stage')]


class EngineTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir_audio = os.path.join(self.tmp.name, 'audio')
        self.dir_out = os.path.join(self.tmp.name, 'out')
        os.makedirs(os.path.join(self.dir_audio, 'siteA'))

    def add_wav(self, relpath, seconds=6, samplerate=16000, seed=0):
        path = os.path.join(self.dir_audio, relpath)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rng = np.random.default_rng(seed)
        sf.write(path, (rng.standard_normal(int(seconds * samplerate)) * 0.05).astype('float32'),
                 samplerate)
        return path

    def add_fixture(self, name, relpath=None):
        path = os.path.join(self.dir_audio, relpath or name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copyfile(ctx.fixture(name), path)
        return path

    def analyze(self, *extra, stdin='', expect_success=True):
        argv = [sys.executable, 'buzzdetect_cli.py',
                '--modelname', MODEL,
                '--dir_audio', self.dir_audio,
                '--dir_out', self.dir_out,
                '--chunklength', '5',
                '--analyzers_cpu', '1',
                *extra]
        completed = subprocess.run(argv, cwd=ctx.DIR_ENGINE, input=stdin,
                                   capture_output=True, text=True, timeout=300)
        run = Run(completed)
        if expect_success and completed.returncode != 0:
            self.fail(f'engine exited {completed.returncode}\n{completed.stdout}\n{completed.stderr}')
        return run

    def results(self, relpath):
        return os.path.join(self.dir_out, relpath + cfg.SUFFIX_RESULT_COMPLETE)


class TestAnalysis(EngineTestCase):
    def setUp(self):
        super().setUp()
        self.add_wav('siteA/rec.wav', seconds=6)
        self.run1 = self.analyze()

    def test_it_writes_a_completed_result_mirroring_the_audio_tree(self):
        self.assertTrue(os.path.exists(self.results('siteA/rec')))
        self.assertFalse(os.path.exists(
            os.path.join(self.dir_out, 'siteA/rec' + cfg.SUFFIX_RESULT_PARTIAL)))

    def test_the_result_has_a_row_per_frame_from_zero(self):
        df = pd.read_csv(self.results('siteA/rec'))
        self.assertEqual(df['start'][0], 0.0)
        self.assertEqual(list(df['start']), sorted(df['start']))
        self.assertEqual(len(set(df['start'])), len(df))
        self.assertAlmostEqual(df['start'][1] - df['start'][0], FRAMELENGTH, places=6)
        # 6 s of audio at 0.96 s per frame, and never past the end of the file.
        self.assertEqual(len(df), 7)

    def test_activations_are_written_for_every_class(self):
        df = pd.read_csv(self.results('siteA/rec'))
        classes = json.loads(read(os.path.join(cfg.DIR_MODELS, MODEL, 'config_model.json')))['classes']
        self.assertEqual(set(df.columns), {'start'} | {'activation_' + c for c in classes})

    def test_it_claims_the_output_folder_with_a_manifest(self):
        manifest = read_manifest(self.dir_out)
        self.assertEqual(manifest['modelname'], MODEL)
        self.assertEqual(manifest['output_mode'], 'activations')
        # A CPU worker only ever runs the full-precision graph.
        self.assertEqual(manifest['inference_dtype'], 'fp32')

    def test_it_leaves_a_log_beside_the_results(self):
        self.assertTrue(any(n.endswith('.log') for n in os.listdir(self.dir_out)))

    def test_it_reports_the_startup_stages_in_order(self):
        stages = self.run1.stages()
        for stage in ('starting', 'scanning', 'loading', 'analyzing'):
            self.assertIn(stage, stages)
        self.assertEqual(stages[:1], ['starting'])
        self.assertLess(stages.index('scanning'), stages.index('analyzing'))

    def test_it_announces_the_file_before_it_analyzes_it(self):
        starts = self.run1.of('file_start')
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]['path'], 'siteA/rec.wav')
        self.assertAlmostEqual(starts[0]['duration'], 6.0, places=2)
        self.assertAlmostEqual(starts[0]['work_seconds'], 6.0, places=2)

    def test_the_discovery_walk_reports_every_file_then_finishes(self):
        paths = [p for e in self.run1.of('manifest') for p in e['paths']]
        self.assertEqual(paths, ['siteA/rec.wav'])
        self.assertEqual(self.run1.of('manifest_done')[0]['count'], 1)
        sizes = [b for e in self.run1.of('manifest') for b in e['bytes']]
        self.assertEqual(sizes, [os.path.getsize(os.path.join(self.dir_audio, 'siteA/rec.wav'))])

    def test_the_chunks_add_up_to_the_work_the_file_start_promised(self):
        # The frontend's progress bar sums chunk lengths against work_seconds;
        # if these disagree a bar either stalls short of the end or overruns.
        work = self.run1.of('file_start')[0]['work_seconds']
        done = sum(e['chunk_end'] - e['chunk_start'] for e in self.run1.of('chunk_done'))
        self.assertAlmostEqual(done, work, places=6)

    def test_exactly_the_last_chunk_is_flagged_done(self):
        flags = [e['done'] for e in self.run1.of('chunk_done')]
        self.assertEqual(flags.count(True), 1)
        self.assertTrue(flags[-1])

    def test_chunks_are_contiguous_and_cover_the_file(self):
        chunks = sorted((e['chunk_start'], e['chunk_end']) for e in self.run1.of('chunk_done'))
        self.assertEqual(chunks[0][0], 0.0)
        self.assertAlmostEqual(chunks[-1][1], 6.0, places=2)
        for a, b in zip(chunks, chunks[1:]):
            self.assertEqual(a[1], b[0])

    def test_no_progress_line_reaches_the_log_pane_as_text(self):
        # Rust routes anything without the marker to the log pane; a progress
        # line that failed to parse would show up there as noise.
        for line in self.run1.stdout.splitlines():
            if 'BDPROGRESS' in line:
                self.assertTrue(line.startswith(MARKER), line)


class TestSkipping(EngineTestCase):
    def test_an_already_analyzed_file_is_skipped_on_a_second_run(self):
        self.add_wav('siteA/rec.wav', seconds=3)
        self.analyze()
        before = read(self.results('siteA/rec'))

        again = self.analyze()
        self.assertEqual([e['reason'] for e in again.of('file_skip')], ['already_analyzed'])
        self.assertEqual(again.of('chunk_done'), [])
        self.assertEqual(read(self.results('siteA/rec')), before)

    def test_a_file_too_small_to_be_audio_is_skipped_not_attempted(self):
        path = os.path.join(self.dir_audio, 'siteA', 'stub.wav')
        with open(path, 'wb') as f:
            f.write(b'RIFF' + b'\0' * 100)
        self.add_wav('siteA/rec.wav', seconds=3)
        run = self.analyze()
        skips = {e['path']: e['reason'] for e in run.of('file_skip')}
        self.assertEqual(skips.get('siteA/stub.wav'), 'too_small')
        self.assertTrue(os.path.exists(self.results('siteA/rec')))

    def test_two_files_whose_results_would_collide(self):
        # rec.wav and rec.mp3 share an ident, so they'd write the same result.
        self.add_wav('siteA/rec.wav', seconds=3)
        self.add_fixture('tiny.mp3', 'siteA/rec.mp3')
        run = self.analyze()
        self.assertIn('name_conflict', [e['reason'] for e in run.of('file_skip')])


class TestOnly(EngineTestCase):
    def setUp(self):
        super().setUp()
        self.add_wav('siteA/rec.wav', seconds=3)
        self.add_wav('siteB/other.wav', seconds=3, seed=1)

    def test_it_analyzes_just_the_named_file_where_a_folder_run_would_put_it(self):
        run = self.analyze('--only', 'siteA/rec.wav')
        self.assertTrue(os.path.exists(self.results('siteA/rec')))
        self.assertFalse(os.path.exists(self.results('siteB/other')))
        self.assertEqual([p for e in run.of('manifest') for p in e['paths']], ['siteA/rec.wav'])
        self.assertTrue(os.path.exists(os.path.join(self.dir_out, FNAME_MANIFEST)))

    def test_an_absolute_path_inside_the_folder_names_the_same_file(self):
        self.analyze('--only', os.path.join(self.dir_audio, 'siteA', 'rec.wav'))
        self.assertTrue(os.path.exists(self.results('siteA/rec')))
        self.assertFalse(os.path.exists(self.results('siteB/other')))

    def test_an_already_analyzed_file_is_skipped(self):
        self.analyze('--only', 'siteA/rec.wav')
        again = self.analyze('--only', 'siteA/rec.wav')
        self.assertEqual([e['reason'] for e in again.of('file_skip')], ['already_analyzed'])
        self.assertEqual(again.of('chunk_done'), [])

    def test_names_it_cannot_use_are_reported_and_nothing_else_is_analyzed(self):
        outside = os.path.join(self.tmp.name, 'elsewhere.wav')
        shutil.copyfile(os.path.join(self.dir_audio, 'siteA', 'rec.wav'), outside)
        run = self.analyze('--only', 'siteA/missing.wav', '../elsewhere.wav', outside, 'siteA/notes.txt')
        self.assertEqual(run.of('chunk_done'), [])
        self.assertFalse(os.path.exists(self.results('siteA/rec')))
        self.assertFalse(os.path.exists(self.results('siteB/other')))
        said = run.stdout + run.stderr
        self.assertIn('no such file', said)
        self.assertEqual(said.count('not inside the audio folder'), 2)
        self.assertIn('not a supported audio format', said)


class TestSingleFile(EngineTestCase):
    """An audio file where the folder goes: the run is that one file."""

    def setUp(self):
        super().setUp()
        self.path = self.add_wav('siteA/rec.wav', seconds=3)
        self.add_wav('siteA/other.wav', seconds=3, seed=1)

    def run_file(self, out, *extra):
        argv = [sys.executable, 'buzzdetect_cli.py', '--modelname', MODEL,
                '--dir_audio', self.path, '--dir_out', out,
                '--chunklength', '5', '--analyzers_cpu', '1', *extra]
        completed = subprocess.run(argv, cwd=ctx.DIR_ENGINE, input='', capture_output=True,
                                   text=True, timeout=300)
        return Run(completed)

    def test_into_a_folder_it_writes_name_buzzdetect_csv_and_nothing_else(self):
        run = self.run_file(self.dir_out)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.dir_out, 'rec' + cfg.SUFFIX_RESULT_COMPLETE)))
        self.assertFalse(os.path.exists(os.path.join(self.dir_out, 'other' + cfg.SUFFIX_RESULT_COMPLETE)))
        self.assertTrue(os.path.exists(os.path.join(self.dir_out, FNAME_MANIFEST)))

    def test_into_a_csv_it_writes_that_file_with_the_manifest_beside_it(self):
        out = os.path.join(self.dir_out, 'mine.csv')
        run = self.run_file(out)
        self.assertEqual(run.returncode, 0, run.stderr)
        df = pd.read_csv(out)
        self.assertEqual(df['start'].iloc[0], 0)
        self.assertTrue(os.path.exists(os.path.join(self.dir_out, FNAME_MANIFEST)))
        self.assertFalse(any(f.endswith(cfg.SUFFIX_RESULT_PARTIAL) for f in os.listdir(self.dir_out)))
        self.assertFalse(os.path.exists(os.path.join(self.dir_out, 'rec' + cfg.SUFFIX_RESULT_COMPLETE)))

    def test_a_finished_csv_is_not_analyzed_again(self):
        out = os.path.join(self.dir_out, 'mine.csv')
        self.run_file(out)
        again = self.run_file(out)
        self.assertEqual(again.of('chunk_done'), [])

    def test_an_output_file_that_is_not_a_csv_is_refused(self):
        os.makedirs(self.dir_out)
        out = os.path.join(self.dir_out, 'notes.txt')
        with open(out, 'w') as f:
            f.write('x')
        run = self.run_file(out)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('Output must either be a directory or a .csv file', run.stderr)
        self.assertEqual([e['message'] for e in run.of('error')],
                         ['Output must either be a directory or a .csv file'])

    def test_without_a_manifest_it_writes_results_alone_and_ignores_one_there(self):
        run = self.run_file(self.dir_out, '--write_manifest', 'false')
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.dir_out, 'rec' + cfg.SUFFIX_RESULT_COMPLETE)))
        self.assertFalse(os.path.exists(os.path.join(self.dir_out, FNAME_MANIFEST)))
        # A manifest from other settings neither blocks the run nor is touched.
        with open(os.path.join(self.dir_out, FNAME_MANIFEST), 'w') as f:
            json.dump({'modelname': 'other', 'output_mode': 'activations', 'classes_out': ['x']}, f)
        os.remove(os.path.join(self.dir_out, 'rec' + cfg.SUFFIX_RESULT_COMPLETE))
        again = self.run_file(self.dir_out, '--write_manifest', 'false')
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.dir_out, 'rec' + cfg.SUFFIX_RESULT_COMPLETE)))
        self.assertEqual(read_manifest(self.dir_out)['modelname'], 'other')

    def test_a_csv_output_for_a_folder_is_refused(self):
        run = self.analyze_raw(os.path.join(self.dir_out, 'mine.csv'))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('needs a single audio file', run.stderr)

    def analyze_raw(self, out):
        argv = [sys.executable, 'buzzdetect_cli.py', '--modelname', MODEL,
                '--dir_audio', self.dir_audio, '--dir_out', out, '--analyzers_cpu', '1']
        return Run(subprocess.run(argv, cwd=ctx.DIR_ENGINE, input='', capture_output=True,
                                  text=True, timeout=300))


class TestResuming(EngineTestCase):
    def test_a_part_analyzed_file_is_finished_without_redoing_the_start(self):
        self.add_wav('siteA/rec.wav', seconds=20)
        self.analyze()

        # Rewind it: keep the first half as a partial, as an interrupted run
        # would have left it.
        df = pd.read_csv(self.results('siteA/rec'))
        keep = df.iloc[:len(df) // 2]
        os.remove(self.results('siteA/rec'))
        partial = os.path.join(self.dir_out, 'siteA/rec' + cfg.SUFFIX_RESULT_PARTIAL)
        keep.to_csv(partial, index=False)

        run = self.analyze()
        self.assertAlmostEqual(run.of('file_start')[0]['duration'], 20.0, places=2)
        self.assertLess(run.of('file_start')[0]['work_seconds'], 20.0)
        # Nothing re-read from the part already covered.
        self.assertGreaterEqual(min(e['chunk_start'] for e in run.of('chunk_done')),
                                keep['start'].max())

        finished = pd.read_csv(self.results('siteA/rec'))
        self.assertFalse(os.path.exists(partial))
        self.assertEqual(len(set(finished['start'])), len(finished))
        self.assertEqual(list(finished['start']), sorted(finished['start']))
        self.assertEqual(len(finished), len(df))


class TestChunkLength(EngineTestCase):
    """Results must not depend on where the chunks fall.

    heavy_v1 reads nearly two frames of audio for each one it scores, so a
    chunk's last frame used to be computed against zeros where the next chunk's
    audio belonged, and moved by up to ~0.5. Separately, chunk starts were
    truncated from float seconds, which at 44.1 kHz put some (18.24 s and
    22.08 s here) a sample early and shifted every frame in them.

    One-frame chunks put a seam on every frame. The remaining tolerance is
    resampling each chunk on its own rather than the file in one pass, which
    is ~1e-3; both failures were hundreds of times that.
    """

    def test_one_frame_chunks_agree_with_one_chunk(self):
        rate = 44100
        t = np.arange(24 * rate) / rate
        rng = np.random.default_rng(3)
        # Something with structure for the model to respond to: a buzz-like
        # harmonic stack that comes and goes, over field-recording-level noise.
        buzz = sum(np.sin(2 * np.pi * 220 * h * t) / h for h in range(1, 8))
        gate = (np.sin(2 * np.pi * t / 7) > 0).astype(float)
        audio = 0.05 * buzz * gate + 0.005 * rng.standard_normal(len(t))
        path = os.path.join(self.dir_audio, 'siteA', 'rec.wav')
        sf.write(path, audio.astype('float32'), rate, subtype='FLOAT')

        def run(chunklength):
            self.dir_out = os.path.join(self.tmp.name, f'out_{chunklength}')
            self.analyze('--modelname', 'heavy_v1', '--classes_out', 'all',
                         '--chunklength', chunklength)
            return pd.read_csv(self.results('siteA/rec')).sort_values('start')

        whole = run('100')
        split = run('0.96')
        self.assertEqual(list(split['start']), list(whole['start']))
        columns = [c for c in whole.columns if c.startswith('activation_')]
        diff = split[columns].to_numpy() - whole[columns].to_numpy()
        self.assertLess(np.abs(diff).max(), 0.02)


class TestManifestLock(EngineTestCase):
    def setUp(self):
        super().setUp()
        self.add_wav('siteA/rec.wav', seconds=3)
        self.analyze('--classes_out', 'ins_buzz', 'frog')

    def test_matching_settings_just_run(self):
        run = self.analyze('--classes_out', 'frog', 'ins_buzz')
        self.assertNotIn('already contains results', run.stdout)

    def test_a_conflict_is_explained_and_declining_analyzes_nothing(self):
        self.add_wav('siteA/other.wav', seconds=3)
        run = self.analyze('--classes_out', 'ins_buzz', stdin='n\n')
        self.assertIn('already contains results', run.stdout)
        self.assertIn('output classes differ', run.stdout)
        self.assertEqual(run.of('chunk_done'), [])
        self.assertFalse(os.path.exists(self.results('siteA/other')))

    def test_accepting_adopts_the_folders_settings_rather_than_the_requested_ones(self):
        self.add_wav('siteA/other.wav', seconds=3)
        self.analyze('--classes_out', 'ins_buzz', stdin='y\n')
        df = pd.read_csv(self.results('siteA/other'))
        self.assertEqual(set(df.columns), {'start', 'activation_frog', 'activation_ins_buzz'})
        self.assertEqual(read_manifest(self.dir_out)['classes_out'], ['frog', 'ins_buzz'])

    def test_the_manifest_is_not_rewritten_by_a_matching_run(self):
        path = os.path.join(self.dir_out, FNAME_MANIFEST)
        before = read(path)
        self.analyze('--classes_out', 'frog', 'ins_buzz')
        self.assertEqual(read(path), before)


class TestInferenceDtypeLock(EngineTestCase):
    """A folder written in fp16 refuses an fp32 run, and the reverse. Faked by
    editing the manifest, so it runs on machines with no GPU at all."""

    def test_a_folder_recorded_at_another_precision_is_refused(self):
        self.add_wav('siteA/rec.wav', seconds=3)
        self.analyze()
        path = os.path.join(self.dir_out, FNAME_MANIFEST)
        manifest = json.loads(read(path))
        manifest['inference_dtype'] = 'fp16'
        with open(path, 'w') as f:
            json.dump(manifest, f)

        self.add_wav('siteA/other.wav', seconds=3)
        # 'y' is what the desktop app always answers; it must not adopt this.
        run = self.analyze(stdin='y\n')
        self.assertIn("inference_dtype: existing='fp16', requested='fp32'", run.stdout + run.stderr)
        self.assertEqual(run.of('chunk_done'), [])
        self.assertFalse(os.path.exists(self.results('siteA/other')))
        self.assertEqual(read_manifest(self.dir_out)['inference_dtype'], 'fp16')

    def test_a_folder_from_before_it_was_recorded_gains_it(self):
        self.add_wav('siteA/rec.wav', seconds=3)
        self.analyze()
        path = os.path.join(self.dir_out, FNAME_MANIFEST)
        manifest = json.loads(read(path))
        del manifest['inference_dtype']
        with open(path, 'w') as f:
            json.dump(manifest, f)

        self.add_wav('siteA/other.wav', seconds=3)
        self.analyze()
        self.assertTrue(os.path.exists(self.results('siteA/other')))
        self.assertEqual(read_manifest(self.dir_out)['inference_dtype'], 'fp32')


class TestDetections(EngineTestCase):
    def test_precision_switches_the_whole_folder_to_detections(self):
        self.add_wav('siteA/rec.wav', seconds=3)
        run = self.analyze('--precision', '0.95')
        self.assertEqual(run.returncode, 0)
        df = pd.read_csv(self.results('siteA/rec'))
        self.assertEqual(list(df.columns), ['start', 'detections_ins_buzz'])
        self.assertTrue(set(df['detections_ins_buzz']) <= {0, 1})
        self.assertEqual(read_manifest(self.dir_out)['output_mode'], 'detections')


class TestGain(EngineTestCase):
    def test_gain_is_the_same_as_louder_source_audio(self):
        quiet = self.add_wav('siteA/rec.wav', seconds=3)
        self.analyze('--gain', '4')
        with_gain = pd.read_csv(self.results('siteA/rec'))
        self.assertEqual(read_manifest(self.dir_out)['gain'], 4.0)

        samples, sr = sf.read(quiet, dtype='float32')
        sf.write(quiet, samples * 4, sr)
        self.dir_out = os.path.join(self.tmp.name, 'out_loud')
        self.analyze()
        louder = pd.read_csv(self.results('siteA/rec'))

        unity = os.path.join(self.tmp.name, 'out_unity')
        sf.write(quiet, samples, sr)
        self.dir_out = unity
        self.analyze()
        untouched = pd.read_csv(self.results('siteA/rec'))

        cols = [c for c in with_gain.columns if c != 'start']
        np.testing.assert_allclose(with_gain[cols], louder[cols], atol=1e-3)
        self.assertFalse(np.allclose(with_gain[cols], untouched[cols], atol=1e-3))

    def test_gain_must_be_positive(self):
        self.add_wav('siteA/rec.wav', seconds=3)
        run = self.analyze('--gain', '0', expect_success=False)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('--gain', run.stderr)

    def test_a_different_gain_conflicts_with_the_folder(self):
        self.add_wav('siteA/rec.wav', seconds=3)
        self.analyze('--gain', '2')
        run = self.analyze('--gain', '0.5', stdin='n\n')
        self.assertIn('gain: existing=2.0, requested=0.5', run.stdout)


class TestFormats(EngineTestCase):
    def test_an_mp3_is_analyzed_through_our_own_driver(self):
        self.add_fixture('truncating.mp3', 'siteA/rec.mp3')
        run = self.analyze()
        self.assertTrue(os.path.exists(self.results('siteA/rec')))
        df = pd.read_csv(self.results('siteA/rec'))
        self.assertGreater(len(df), 0)
        self.assertAlmostEqual(df['start'].max(),
                               run.of('file_start')[0]['duration'] - FRAMELENGTH, delta=2 * FRAMELENGTH)

    def test_a_stereo_file_is_mixed_down_rather_than_refused(self):
        self.add_fixture('stereo.mp3', 'siteA/stereo.mp3')
        self.analyze()
        self.assertTrue(os.path.exists(self.results('siteA/stereo')))

    def test_a_file_that_is_not_audio_at_all_is_never_offered_to_a_driver(self):
        self.add_wav('siteA/rec.wav', seconds=3)
        with open(os.path.join(self.dir_audio, 'siteA', 'notes.txt'), 'w') as f:
            f.write('x' * 10000)
        run = self.analyze()
        self.assertNotIn('notes.txt', [p for e in run.of('manifest') for p in e['paths']])
        self.assertTrue(os.path.exists(self.results('siteA/rec')))


class TestEmptyInput(EngineTestCase):
    def test_a_folder_with_no_audio_finishes_instead_of_hanging(self):
        run = self.analyze()
        self.assertEqual(run.returncode, 0)
        self.assertEqual(run.of('chunk_done'), [])


class TestProbeGpu(EngineTestCase):
    def test_it_answers_with_one_json_line_and_needs_no_other_arguments(self):
        completed = subprocess.run(
            [sys.executable, 'buzzdetect_cli.py', '--probe_gpu'],
            cwd=ctx.DIR_ENGINE, capture_output=True, text=True, timeout=300)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertIsInstance(payload['gpu_providers'], list)


if __name__ == '__main__':
    unittest.main()
