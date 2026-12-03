"""src/pipeline/single_file.py: an audio file in, a folder or a .csv out."""

import os
import tempfile
import unittest

import tests._context as ctx  # noqa: F401

from src.pipeline.single_file import (MSG_CSV_NEEDS_FILE, MSG_OUTPUT_KIND,
                                      resolve_run_paths)


class TestResolveRunPaths(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.audio = os.path.join(self.root, 'audio')
        os.makedirs(self.audio)
        self.file = os.path.join(self.audio, 'rec.wav')
        open(self.file, 'wb').close()
        self.out = os.path.join(self.root, 'out')

    def test_a_folder_in_and_out_passes_through(self):
        p = resolve_run_paths(self.audio, self.out)
        self.assertEqual((p.dir_audio, p.dir_out, p.only, p.results_csv), (self.audio, self.out, None, None))

    def test_a_file_into_a_folder_walks_its_own_folder_for_just_it(self):
        p = resolve_run_paths(self.file, self.out)
        self.assertEqual((p.dir_audio, p.dir_out, p.only, p.results_csv), (self.audio, self.out, ['rec.wav'], None))

    def test_a_file_into_a_csv_names_the_result_and_writes_beside_it(self):
        csv = os.path.join(self.out, 'Mine.CSV')
        p = resolve_run_paths(self.file, csv)
        self.assertEqual((p.dir_out, p.results_csv), (self.out, csv))

    def test_resolving_twice_changes_nothing(self):
        first = resolve_run_paths(self.file, os.path.join(self.out, 'mine.csv'))
        again = resolve_run_paths(first.dir_audio, first.dir_out, first.only, first.results_csv)
        self.assertEqual(first, again)

    def test_an_existing_output_file_that_is_not_a_csv_is_refused(self):
        notes = os.path.join(self.root, 'notes.txt')
        open(notes, 'w').close()
        for audio in (self.file, self.audio):
            with self.assertRaisesRegex(ValueError, MSG_OUTPUT_KIND):
                resolve_run_paths(audio, notes)

    def test_a_folder_named_like_a_csv_is_still_a_folder(self):
        folder = os.path.join(self.root, 'odd.csv')
        os.makedirs(folder)
        p = resolve_run_paths(self.file, folder)
        self.assertEqual((p.dir_out, p.results_csv), (folder, None))

    def test_a_csv_output_needs_a_file_in(self):
        with self.assertRaisesRegex(ValueError, MSG_CSV_NEEDS_FILE):
            resolve_run_paths(self.audio, os.path.join(self.out, 'mine.csv'))

    def test_only_cannot_narrow_a_single_file(self):
        with self.assertRaises(ValueError):
            resolve_run_paths(self.file, self.out, only=['rec.wav'])


if __name__ == '__main__':
    unittest.main()
