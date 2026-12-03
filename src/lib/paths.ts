// Path display helpers. Paths here can use either separator: the user may be
// on Windows, and an output folder may have been typed by hand.

/** The last component of a path, ignoring any trailing separator. */
export function baseName(path: string): string {
	return splitPath(path).leaf;
}

/**
 * Splits a path into the part that can be abbreviated (`parent`, which keeps
 * its trailing separator) and the final component (`leaf`), which is usually
 * what identifies the folder.
 */
export function splitPath(path: string): { parent: string; leaf: string } {
	const trimmed = path.replace(/[\\/]+$/, '');
	const i = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
	if (i < 0) return { parent: '', leaf: trimmed || path };
	return { parent: trimmed.slice(0, i + 1), leaf: trimmed.slice(i + 1) || trimmed };
}

/** What is at a path on disk, as the `path_kind` command reports it. */
export type PathKind = 'dir' | 'file' | 'missing';

// Kept word for word with engine/src/pipeline/single_file.py, which refuses
// the same paths if a run gets past the form.
export const MSG_OUTPUT_KIND = 'Output must either be a directory or a .csv file';
export const MSG_CSV_NEEDS_FILE = 'A .csv output needs a single audio file as input, not a folder';

/**
 * Whether the output names a result file rather than a folder: a path ending
 * in .csv that isn't already a folder. Then the run's manifest and log go in
 * the folder that holds it.
 */
export function outputIsCsv(out: string, outKind: PathKind): boolean {
	return outKind !== 'dir' && /\.csv$/i.test(out.trim());
}

/**
 * Why an input/output pair can't be a run, or null if it can. An audio file
 * may go to a folder or to a .csv; a folder of audio only to a folder. Only a
 * path that exists can be refused for being a file: one that doesn't yet is a
 * folder the run will create, unless it ends in .csv.
 */
export function outputProblem(audioKind: PathKind, out: string, outKind: PathKind): string | null {
	if (!out) return null;
	if (outputIsCsv(out, outKind)) return audioKind === 'file' ? null : MSG_CSV_NEEDS_FILE;
	if (outKind === 'file') return MSG_OUTPUT_KIND;
	return null;
}

/** The folder holding a path: everything before its last separator. */
export function parentDir(path: string): string {
	return splitPath(path).parent.replace(/(?<=.)[\\/]+$/, '');
}
