import { describe, expect, it } from 'vitest';
import {
	baseName,
	MSG_CSV_NEEDS_FILE,
	MSG_OUTPUT_KIND,
	outputIsCsv,
	outputProblem,
	parentDir,
	splitPath
} from './paths';

describe('splitPath', () => {
	it('separates the final folder from its parent', () => {
		expect(splitPath('/Users/luke/Documents/audio')).toEqual({
			parent: '/Users/luke/Documents/',
			leaf: 'audio'
		});
	});
	it('ignores a trailing separator', () => {
		expect(splitPath('/data/site A/')).toEqual({ parent: '/data/', leaf: 'site A' });
	});
	it('handles Windows paths', () => {
		expect(splitPath('C:\\Users\\luke\\out')).toEqual({ parent: 'C:\\Users\\luke\\', leaf: 'out' });
	});
	it('has no parent for a bare name or empty path', () => {
		expect(splitPath('audio')).toEqual({ parent: '', leaf: 'audio' });
		expect(splitPath('')).toEqual({ parent: '', leaf: '' });
	});
	it('keeps the root as the leaf of "/"', () => {
		expect(baseName('/')).toBe('/');
	});
});

describe('outputProblem', () => {
	it('lets an audio file go to a folder or a .csv', () => {
		expect(outputProblem('file', '/out', 'dir')).toBeNull();
		expect(outputProblem('file', '/out/new', 'missing')).toBeNull();
		expect(outputProblem('file', '/out/mine.CSV', 'missing')).toBeNull();
		expect(outputProblem('file', '/out/mine.csv', 'file')).toBeNull();
	});
	it('refuses an output file that is not a .csv', () => {
		expect(outputProblem('file', '/out/notes.txt', 'file')).toBe(MSG_OUTPUT_KIND);
		expect(outputProblem('dir', '/out/notes.txt', 'file')).toBe(MSG_OUTPUT_KIND);
	});
	it('refuses a .csv output for a folder of audio', () => {
		expect(outputProblem('dir', '/out/mine.csv', 'missing')).toBe(MSG_CSV_NEEDS_FILE);
	});
	it('takes a folder named like a .csv as a folder', () => {
		expect(outputIsCsv('/out/odd.csv', 'dir')).toBe(false);
		expect(outputProblem('dir', '/out/odd.csv', 'dir')).toBeNull();
	});
	it('says nothing about an empty output', () => {
		expect(outputProblem('dir', '', 'missing')).toBeNull();
	});
});

describe('parentDir', () => {
	it('drops the last component', () => {
		expect(parentDir('/out/site/mine.csv')).toBe('/out/site');
		expect(parentDir('C:\\out\\mine.csv')).toBe('C:\\out');
	});
	it('keeps the root', () => {
		expect(parentDir('/mine.csv')).toBe('/');
	});
});
