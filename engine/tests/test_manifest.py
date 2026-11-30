"""src/pipeline/manifest.py: the output folder's schema lock.

Both sides of the app enforce this independently -- Python here, the Svelte
frontend in checkManifest() -- so the rules it encodes are worth pinning down.
"""

import json
import os
import tempfile
import unittest

import tests._context as ctx  # noqa: F401

from src.pipeline import manifest as mf


def activations(classes=('ins_buzz', 'frog'), modelname='m', framehop_prop=1):
    return mf.build_manifest(modelname, framehop_prop, None, list(classes))


def detections(precision=0.95, modelname='m', framehop_prop=1):
    return mf.build_manifest(modelname, framehop_prop, precision, 'all')


class TestBuildManifest(unittest.TestCase):
    def test_no_precision_means_activations(self):
        m = activations()
        self.assertEqual(m['output_mode'], 'activations')
        self.assertIsNone(m['precision'])

    def test_precision_means_detections(self):
        m = detections()
        self.assertEqual(m['output_mode'], 'detections')
        # The class list doesn't shape a detections result, so it isn't locked.
        self.assertIsNone(m['classes_out'])

    def test_classes_are_sorted_so_selection_order_does_not_matter(self):
        self.assertEqual(activations(['b', 'a', 'c'])['classes_out'], ['a', 'b', 'c'])

    def test_records_every_locked_key(self):
        self.assertEqual(set(activations()), set(mf.KEYS_LOCKED) | {'output_mode'})

    def test_paths_are_recorded_absolute_when_given(self):
        m = mf.build_manifest('m', 1, None, ['a'], dir_audio='in', dir_out='out')
        self.assertEqual(m['dir_audio'], os.path.abspath('in'))
        self.assertEqual(m['dir_out'], os.path.abspath('out'))

    def test_model_facts_are_recorded_when_known(self):
        m = mf.build_manifest('m', 1, None, ['ins_buzz'], framelength_s=0.96,
                              thresholds={'ins_buzz': -1.2})
        self.assertEqual(m['framelength_s'], 0.96)
        self.assertEqual(m['thresholds'], {'ins_buzz': -1.2})

    def test_a_model_without_thresholds_records_no_key(self):
        self.assertNotIn('thresholds', mf.build_manifest('m', 1, None, ['a'], framelength_s=0.96))


class TestReadWrite(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir_out = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_manifest_reads_as_none(self):
        self.assertIsNone(mf.read_manifest(self.dir_out))

    def test_round_trip(self):
        m = activations()
        mf.write_manifest(self.dir_out, m)
        self.assertEqual(mf.read_manifest(self.dir_out), m)

    def test_write_creates_the_folder(self):
        nested = os.path.join(self.dir_out, 'a', 'b')
        mf.write_manifest(nested, activations())
        self.assertTrue(os.path.exists(os.path.join(nested, mf.FNAME_MANIFEST)))

    def test_written_file_is_readable_json_at_the_documented_name(self):
        mf.write_manifest(self.dir_out, activations())
        with open(os.path.join(self.dir_out, 'buzzdetect_manifest.json')) as f:
            self.assertEqual(json.load(f)['modelname'], 'm')


class TestDiff(unittest.TestCase):
    def test_identical_manifests_do_not_conflict(self):
        self.assertEqual(mf.diff_manifests(activations(), activations()), [])

    def test_class_order_is_not_a_conflict(self):
        self.assertEqual(mf.diff_manifests(activations(['a', 'b']), activations(['b', 'a'])), [])

    def test_class_set_change_is_reported_both_ways(self):
        conflicts = mf.diff_manifests(activations(['a', 'b']), activations(['b', 'c']))
        self.assertEqual(len(conflicts), 1)
        self.assertIn('added c', conflicts[0])
        self.assertIn('removed a', conflicts[0])

    def test_model_change_conflicts(self):
        conflicts = mf.diff_manifests(activations(modelname='old'), activations(modelname='new'))
        self.assertTrue(any('modelname' in c for c in conflicts))

    def test_mode_change_conflicts(self):
        conflicts = mf.diff_manifests(activations(), detections())
        self.assertTrue(any('output_mode' in c for c in conflicts))

    def test_framehop_change_conflicts(self):
        conflicts = mf.diff_manifests(activations(framehop_prop=1), activations(framehop_prop=0.5))
        self.assertTrue(any('framehop_prop' in c for c in conflicts))

    def test_every_locked_key_is_actually_checked(self):
        for key in mf.KEYS_LOCKED:
            with self.subTest(key=key):
                current = dict(activations())
                current[key] = ['sentinel'] if key == 'classes_out' else 'sentinel'
                self.assertTrue(mf.diff_manifests(activations(), current))

    def test_decode_quality_locks_the_folder(self):
        hq = mf.build_manifest('m', 1, None, ['a'], full_quality_decode=True)
        qq = mf.build_manifest('m', 1, None, ['a'], full_quality_decode=False)
        self.assertTrue(any('full_quality_decode' in c for c in mf.diff_manifests(hq, qq)))
        self.assertEqual(mf.diff_manifests(qq, qq), [])

    def test_a_manifest_from_before_decode_quality_was_recorded_is_full_quality(self):
        # Resampling was HQ until QQ became the default.
        legacy = {k: v for k, v in mf.build_manifest('m', 1, None, ['a']).items()
                  if k != 'full_quality_decode'}
        self.assertEqual(
            mf.diff_manifests(legacy, mf.build_manifest('m', 1, None, ['a'], full_quality_decode=True)), [])
        self.assertTrue(
            mf.diff_manifests(legacy, mf.build_manifest('m', 1, None, ['a'], full_quality_decode=False)))

    def test_gain_locks_the_folder(self):
        quiet = mf.build_manifest('m', 1, None, ['a'], gain=0.5)
        loud = mf.build_manifest('m', 1, None, ['a'], gain=4)
        self.assertTrue(any('gain' in c for c in mf.diff_manifests(quiet, loud)))
        self.assertEqual(mf.diff_manifests(loud, mf.build_manifest('m', 1, None, ['a'], gain=4.0)), [])

    def test_a_manifest_from_before_gain_was_recorded_is_unity(self):
        legacy = {k: v for k, v in mf.build_manifest('m', 1, None, ['a']).items() if k != 'gain'}
        self.assertEqual(mf.diff_manifests(legacy, mf.build_manifest('m', 1, None, ['a'], gain=1)), [])
        self.assertTrue(mf.diff_manifests(legacy, mf.build_manifest('m', 1, None, ['a'], gain=2)))

    def test_thresholds_do_not_lock_the_folder(self):
        # A re-exported model can change its suggestion; results already
        # written are still the same schema.
        old = mf.build_manifest('m', 1, None, ['a'], thresholds={'a': -1.0})
        new = mf.build_manifest('m', 1, None, ['a'], thresholds={'a': -2.0})
        self.assertEqual(mf.diff_manifests(old, new), [])

    def test_a_key_outside_the_locked_set_is_ignored(self):
        current = dict(activations())
        current['something_new'] = 'value'
        self.assertEqual(mf.diff_manifests(activations(), current), [])


class TestInferenceDtype(unittest.TestCase):
    """fp16 and fp32 results must not share a folder, but folders from before
    the key existed may hold either, so they are not assumed to be one."""

    def at(self, dtype):
        return mf.build_manifest('m', 1, None, ['a'], inference_dtype=dtype)

    def test_recorded_when_known(self):
        self.assertEqual(self.at('fp16')['inference_dtype'], 'fp16')

    def test_not_recorded_when_unknown(self):
        self.assertNotIn('inference_dtype', self.at(None))

    def test_a_change_conflicts(self):
        conflicts = mf.diff_manifests(self.at('fp32'), self.at('fp16'))
        self.assertTrue(any('inference_dtype' in c for c in conflicts))

    def test_a_manifest_from_before_it_was_recorded_accepts_either(self):
        legacy = self.at(None)
        self.assertEqual(mf.diff_manifests(legacy, self.at('fp16')), [])
        self.assertEqual(mf.diff_manifests(legacy, self.at('fp32')), [])

    def test_a_caller_that_does_not_know_it_is_not_refused(self):
        # buzzdetect_cli's reconcile runs before the model is loaded.
        self.assertEqual(mf.diff_manifests(self.at('fp16'), self.at(None)), [])

    def test_an_old_folder_gains_it_and_is_locked_from_then_on(self):
        with tempfile.TemporaryDirectory() as dir_out:
            mf.write_manifest(dir_out, self.at(None))
            ok, _ = mf.check_or_write_manifest(dir_out, self.at('fp16'))
            self.assertTrue(ok)
            self.assertEqual(mf.read_manifest(dir_out)['inference_dtype'], 'fp16')
            ok, msg = mf.check_or_write_manifest(dir_out, self.at('fp32'))
            self.assertFalse(ok)
            self.assertIn('inference_dtype', msg)


class TestDtypeConflict(unittest.TestCase):
    """analyze.dtype_conflict: CPU workers are fp32, so an fp16 run has none."""

    def setUp(self):
        from src.analyze import dtype_conflict
        self.conflict = dtype_conflict

    def test_fp16_with_a_cpu_worker_is_refused(self):
        self.assertIn('CPU analyzers', self.conflict('fp16', 1))

    def test_fp16_on_gpu_workers_alone_is_fine(self):
        self.assertIsNone(self.conflict('fp16', 0))

    def test_fp32_mixes_freely(self):
        self.assertIsNone(self.conflict('fp32', 2))


class TestCheckOrWrite(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir_out = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_folder_is_claimed(self):
        ok, msg = mf.check_or_write_manifest(self.dir_out, activations())
        self.assertTrue(ok)
        self.assertIsNone(msg)
        self.assertEqual(mf.read_manifest(self.dir_out), activations())

    def test_matching_settings_pass(self):
        mf.check_or_write_manifest(self.dir_out, activations())
        ok, msg = mf.check_or_write_manifest(self.dir_out, activations(['frog', 'ins_buzz']))
        self.assertTrue(ok)
        self.assertIsNone(msg)

    def test_a_manifest_from_before_the_info_keys_gains_them(self):
        mf.write_manifest(self.dir_out, activations())
        current = mf.build_manifest('m', 1, None, ['frog', 'ins_buzz'], framelength_s=0.96,
                                    thresholds={'ins_buzz': -1.2})
        ok, _ = mf.check_or_write_manifest(self.dir_out, current)
        self.assertTrue(ok)
        written = mf.read_manifest(self.dir_out)
        self.assertEqual(written['thresholds'], {'ins_buzz': -1.2})
        self.assertEqual(written['framelength_s'], 0.96)

    def test_existing_info_is_not_rewritten(self):
        first = mf.build_manifest('m', 1, None, ['a'], thresholds={'a': -1.0})
        mf.write_manifest(self.dir_out, first)
        mf.check_or_write_manifest(
            self.dir_out, mf.build_manifest('m', 1, None, ['a'], thresholds={'a': -2.0}))
        self.assertEqual(mf.read_manifest(self.dir_out)['thresholds'], {'a': -1.0})

    def test_paths_follow_the_latest_run(self):
        def run(dir_audio):
            return mf.build_manifest('m', 1, None, ['a'], dir_audio=dir_audio, dir_out=self.dir_out)
        mf.check_or_write_manifest(self.dir_out, run('/audio/one'))
        ok, _ = mf.check_or_write_manifest(self.dir_out, run('/audio/two'))
        self.assertTrue(ok)
        self.assertEqual(mf.read_manifest(self.dir_out)['dir_audio'], os.path.abspath('/audio/two'))

    def test_conflicting_settings_are_refused_and_nothing_is_overwritten(self):
        mf.check_or_write_manifest(self.dir_out, activations())
        ok, msg = mf.check_or_write_manifest(self.dir_out, detections())
        self.assertFalse(ok)
        self.assertIn('output_mode', msg)
        self.assertEqual(mf.read_manifest(self.dir_out), activations())


if __name__ == '__main__':
    unittest.main()
