// Persisted analysis settings. Basic settings (model/audio dir/output dir)
// live directly on the page; everything else sits behind Advanced. Whole
// object is round-tripped through localStorage so the app reopens with
// whatever was last used (see buzzdetect's old guisettings.json cache, which
// this replaces).

export const LOGLEVELS = ['NOTSET', 'DEBUG', 'PROGRESS', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'];

// The engine's CPU priority, lowest first; the Advanced slider's stops.
export const PRIORITIES = ['low', 'medium', 'high'] as const;
export type Priority = (typeof PRIORITIES)[number];

export interface Settings {
	modelname: string;
	dirAudio: string;
	dirOut: string;
	// Once the user edits dirOut by hand, model changes stop overwriting it.
	dirOutTouched: boolean;
	classesOut: string[]; // must be non-empty to start a run; defaults to ["ins_buzz"] (or all classes if a model lacks it)
	chunklength: number;
	analyzersCpu: number;
	analyzersGpu: number;
	gpuFp16: boolean;
	// Once the user flips this by hand, the CoreML-detected default stops overwriting it.
	gpuFp16Touched: boolean;
	nStreamers: number | null;
	streamBufferDepth: number | null;
	verbosityPrint: string;
	verbosityLog: string;
	logProgress: boolean;
	benchmark: boolean;
	fullQualityDecode: boolean;
	// Multiplier on the audio before it reaches the model; must be > 0.
	gain: number;
	// Also search folders whose names start with '.'.
	includeHiddenDirs: boolean;
	// CPU priority of the analysis; 'high' is ordinary priority, not a raised one.
	priority: Priority;
}

const STORAGE_KEY = 'buzzdetect.settings';

function defaults(): Settings {
	return {
		modelname: '',
		dirAudio: '',
		dirOut: '',
		dirOutTouched: false,
		classesOut: [],
		chunklength: 200,
		analyzersCpu: 2,
		analyzersGpu: 0,
		gpuFp16: false,
		gpuFp16Touched: false,
		nStreamers: null,
		streamBufferDepth: null,
		verbosityPrint: 'PROGRESS',
		verbosityLog: 'DEBUG',
		logProgress: false,
		benchmark: false,
		fullQualityDecode: false,
		gain: 1,
		includeHiddenDirs: false,
		priority: 'medium'
	};
}

function isAbsolutePath(path: string): boolean {
	return path.startsWith('/') || /^[A-Za-z]:[\\/]/.test(path) || path.startsWith('\\\\');
}

function load(): Settings {
	if (typeof localStorage === 'undefined') return defaults();
	try {
		const raw = localStorage.getItem(STORAGE_KEY);
		if (!raw) return defaults();
		const stored: Settings = { ...defaults(), ...JSON.parse(raw) };
		// Earlier builds defaulted dirOut to a relative path. The engine
		// resolves those against its own working directory, which in an
		// installed app is a read-only directory inside the bundle, so a
		// carried-over relative path fails with a permission error. Drop it
		// and let the current default be re-derived.
		if (stored.dirOut && !isAbsolutePath(stored.dirOut)) {
			stored.dirOut = '';
			stored.dirOutTouched = false;
		}
		return stored;
	} catch {
		return defaults();
	}
}

class SettingsStore {
	value = $state<Settings>(load());
	// While the panel is showing a queued run, `value` is that run's settings
	// and the user's own are parked here. They are what gets persisted, so
	// editing a queued run never becomes the app's remembered settings.
	draft: Settings | null = null;

	save() {
		if (typeof localStorage === 'undefined') return;
		try {
			localStorage.setItem(STORAGE_KEY, JSON.stringify(this.draft ?? this.value));
		} catch {
			// best-effort; a private window or full storage just means no persistence
		}
	}
}

export const settings = new SettingsStore();
