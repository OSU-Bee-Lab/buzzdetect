<script lang="ts">
	import { invoke } from '@tauri-apps/api/core';
	import { listen } from '@tauri-apps/api/event';
	import { getVersion } from '@tauri-apps/api/app';
	import { openUrl } from '@tauri-apps/plugin-opener';
	import { open } from '@tauri-apps/plugin-dialog';
	import { documentDir, join } from '@tauri-apps/api/path';
	import { onMount, untrack } from 'svelte';
	import { SvelteSet } from 'svelte/reactivity';
	import { marked } from 'marked';
	import DOMPurify from 'dompurify';
	import { run, formatDuration, type TreeDir } from '$lib/progress.svelte';
	import { settings, LOGLEVELS, type Settings } from '$lib/settings.svelte';
	import { queue, isEditable, type QueueItem, type QueueStatus } from '$lib/queue.svelte';
	import { baseName, outputIsCsv, outputProblem, parentDir, type PathKind } from '$lib/paths';
	import DirRow from '$lib/DirRow.svelte';
	import FileRows from '$lib/FileRows.svelte';
	import ProgressBar from '$lib/ProgressBar.svelte';
	import PathField from '$lib/PathField.svelte';
	import type { HistorySettings } from '$lib/history';
	import type { ModelInfo, ModelsOverview } from '$lib/modelInfo';

	interface Manifest {
		modelname: string;
		classes_out: string[] | null;
		full_quality_decode: boolean;
		gain: number;
		// 'fp32' | 'fp16'; null for a folder from before the engine recorded it,
		// which may hold either and so matches either.
		inference_dtype: string | null;
	}

	// Every installed model, disabled ones included.
	let installed = $state<ModelInfo[]>([]);
	let modelActionError = $state<string | null>(null);
	let availableClasses = $state<string[]>([]);
	let startError = $state<string | null>(null);
	// Wide enough that the two-column class checklist doesn't clip the longest
	// shipped class name ("ambient_background"/"mech_hum_chainsaw") — sized to
	// that text, not to the unbounded audio/output path fields below it.
	let settingsWidth = $state(380);
	let resizing = false;
	// A SvelteSet, not $state(new Set()): $state doesn't proxy a Set, so the
	// per-folder toggles' add/delete would change nothing on screen.
	const expanded = new SvelteSet<string>();
	// Whether an open folder's files are listed, separate from whether the
	// folder itself is open -- lets "Expand all folders" walk the whole tree
	// without also mounting a row (and progress bar) per file.
	let filesVisible = $state(true);
	let hasAutoExpanded = false;
	let hasStarted = $state(false);
	let manifest = $state<Manifest | null>(null);
	// Assumed true until checked, so a valid folder doesn't flash the warning.
	let dirOutExists = $state(true);
	// What the audio and output fields name on disk. The audio field takes a
	// folder or a single file; the output a folder, or a .csv for a single file.
	let audioKind = $state<PathKind>('dir');
	let outKind = $state<PathKind>('dir');
	// The settings the last launch was given, to tell whether a stopped run can
	// be restarted as it was.
	let startedKey = $state<string | null>(null);
	// What the engine reports about GPU support. Null until the probe answers,
	// which is a real wait -- it spawns the engine and asks onnxruntime to build
	// a session -- so the controls show a checking state rather than flickering
	// from absent to present.
	type GpuStatus = {
		supported: boolean;
		usable: boolean;
		providers: string[];
		detail: string | null;
	};
	let gpu = $state<GpuStatus | null>(null);

	const modelMismatch = $derived(
		manifest !== null &&
			settings.value.modelname !== '' &&
			manifest.modelname !== settings.value.modelname
	);
	const manifestLocked = $derived(manifest !== null && !modelMismatch);
	const outCsv = $derived(outputIsCsv(settings.value.dirOut, outKind));
	const outError = $derived(outputProblem(audioKind, settings.value.dirOut, outKind));

	function startResize(e: PointerEvent) {
		resizing = true;
		(e.target as HTMLElement).setPointerCapture(e.pointerId);
	}
	function onResize(e: PointerEvent) {
		if (!resizing) return;
		settingsWidth = Math.min(600, Math.max(220, e.clientX));
	}
	function stopResize() {
		resizing = false;
	}

	interface RunSnapshot {
		running: boolean;
		started_at_ms: number;
		events: any[];
		logs: { line: string; seq: number }[];
	}

	type Output = Parameters<typeof run.handleOutput>[0][number];
	const FLUSH_MS = 100;
	let pending: Output[] = [];
	let flushTimer: ReturnType<typeof setTimeout> | null = null;

	function queueOutput(item: Output) {
		pending.push(item);
		flushTimer ??= setTimeout(flushOutput, FLUSH_MS);
	}

	function flushOutput() {
		if (flushTimer !== null) clearTimeout(flushTimer);
		flushTimer = null;
		const items = pending;
		pending = [];
		run.handleOutput(items);
	}

	const RELEASES_URL = 'https://github.com/OSU-Bee-Lab/buzzdetect/releases/latest';
	let appVersion = $state('');
	let newVersion = $state<string | null>(null);
	let canInstall = $state(false);
	let installing = $state(false);
	let installError = $state('');
	getVersion().then((v) => (appVersion = v)).catch(() => {});
	// A failed check (offline, no manifest yet) just means no notice.
	invoke<{ version: string } | null>('check_for_update')
		.then((u) => {
			newVersion = u?.version ?? null;
			if (u) invoke<boolean>('can_install_update').then((c) => (canInstall = c));
		})
		.catch(() => {});

	async function installUpdate() {
		installing = true;
		installError = '';
		try {
			// Resolves only on failure; success restarts the app.
			await invoke('install_update');
		} catch (e) {
			installing = false;
			installError = String(e);
		}
	}

	onMount(() => {
		// Live events are held back until the attach below has had its say, so
		// they apply on top of the snapshot rather than before it.
		let held: (() => void)[] | null = [];
		const deliver = (f: () => void) => (held ? held.push(f) : f());

		// The engine announces every audio file as its own event, and a large
		// tree means thousands of them in the first seconds. Applying each as it
		// arrives rebuilt the whole tree per event and starved the UI thread --
		// including the stop button. They are queued and applied together.
		const unlistenProgress = listen<any>('engine-progress', (e) =>
			deliver(() => queueOutput({ kind: 'event', payload: e.payload }))
		);
		const unlistenLog = listen<{ line: string; stderr: boolean; seq: number }>('engine-log', (e) =>
			deliver(() => queueOutput({ kind: 'log', line: e.payload.line, seq: e.payload.seq }))
		);
		const unlistenUse = listen<HistorySettings>('history-use', (e) => useHistorySettings(e.payload));
		// A download, import, removal or ignore in the Models window.
		const unlistenModels = listen('models-changed', async () => {
			if (!panelLocked) await reloadModels();
			refreshModelsBadge();
		});
		// Use this model, from the Models window.
		const unlistenUseModel = listen<string>('models-use', async (e) => {
			if (panelLocked) return;
			if (!installed.some((m) => m.name === e.payload)) await reloadModels();
			if (!installed.some((m) => m.name === e.payload)) return;
			const from = settings.value.modelname;
			settings.value.modelname = e.payload;
			await onModelChange(from);
		});
		const unlistenExit = listen<{ code: number | null }>('engine-exit', (e) =>
			deliver(() => {
				flushOutput();
				// The run may have created the output folder.
				checkManifest();
				if (!run.running) {
					// Already stopped by a failed stop/kill request.
					if (queue.current) finishQueueItem(true);
					return;
				}
				// A cancelled engine is killed, so it exits by signal (null code) or
				// non-zero -- expected, not an error worth showing.
				const cancelled = run.stopping;
				run.stop(!cancelled && e.payload.code !== 0 ? `engine exited with code ${e.payload.code}` : undefined);
				const sum = run.summary;
				if (sum && sum.audioSeconds > 0) {
					invoke('record_run_result', {
						audioSeconds: sum.audioSeconds,
						runtimeSeconds: sum.runtimeSeconds
					}).catch(() => {});
				}
				finishQueueItem(cancelled);
			})
		);

		// An engine can outlive the page that started it (the webview reloads,
		// the run doesn't), so pick up whatever is already running.
		Promise.all([unlistenProgress, unlistenLog, unlistenExit])
			.then(() => invoke<RunSnapshot>('attach_analysis'))
			.then((snap) => {
				if (!snap.running) {
					queue.orphaned();
					return;
				}
				run.reset(snap.started_at_ms);
				hasStarted = true;
				hasAutoExpanded = false;
				expanded.clear();
				filesVisible = true;
				for (const l of snap.logs) run.handleLog(l.line, l.seq);
				for (const ev of snap.events) run.handleEvent(ev);
			})
			.catch(() => queue.orphaned())
			.finally(() => {
				const queued = held ?? [];
				held = null;
				queued.forEach((f) => f());
			});

		invoke<GpuStatus>('gpu_status')
			.then((status) => {
				gpu = status;
				if (!status.usable && settings.value.analyzersGpu !== 0) {
					settings.value.analyzersGpu = 0;
					settings.save();
				}
				// fp16 is a reliable win only on Apple's Neural Engine; on NVIDIA
				// it depends on the card. So default it on for a CoreML-capable
				// machine unless the user has already made a choice of their own.
				if (
					status.usable &&
					!settings.value.gpuFp16Touched &&
					status.providers.includes('CoreMLExecutionProvider')
				) {
					settings.value.gpuFp16 = true;
					settings.save();
				}
			})
			.catch((e) => {
				gpu = {
					supported: true,
					usable: false,
					providers: [],
					detail: `Couldn't check this machine for a GPU: ${e}`
				};
			});

		invoke<ModelInfo[]>('list_models').then((all) => {
			installed = all;
			if (!settings.value.modelname || !all.some((m) => m.name === settings.value.modelname)) {
				settings.value.modelname = all.find((m) => !m.disabled)?.name ?? '';
			}
			onModelChange();
		});
		refreshModelsBadge();
		checkManifest();

		return () => {
			unlistenProgress.then((f) => f());
			unlistenLog.then((f) => f());
			unlistenExit.then((f) => f());
			unlistenUse.then((f) => f());
			unlistenModels.then((f) => f());
			unlistenUseModel.then((f) => f());
			if (flushTimer !== null) clearTimeout(flushTimer);
		};
	});

	// Auto-expand the first top-level directory once a run's file tree
	// starts filling in, so there's always something visible by default.
	$effect(() => {
		const topDirs = run.tree.dirs;
		if (!hasAutoExpanded && topDirs.length > 0) {
			hasAutoExpanded = true;
			expanded.add(topDirs[0].path);
		}
	});

	// The log pane follows new lines only while the user is already at the
	// bottom; scrolling up to read something has to pin the view there, or the
	// next report yanks it away. `logStick` is deliberately not $state — it's
	// read inside the effect below, and making it reactive would re-run the
	// effect (and re-scroll) every time a scroll event flipped it.
	let logPre = $state<HTMLPreElement | null>(null);
	let logDetails = $state<HTMLDetailsElement | null>(null);
	let logStick = true;
	// Slack rather than an exact match: momentum scrolling and sub-pixel
	// layout leave the bottom a pixel or two short of exact.
	const LOG_STICK_SLOP = 24;

	function onLogScroll() {
		if (!logPre) return;
		logStick = logPre.scrollHeight - logPre.scrollTop - logPre.clientHeight <= LOG_STICK_SLOP;
	}

	function scrollLogToBottom() {
		if (!logPre) return;
		logStick = true;
		logPre.scrollTop = logPre.scrollHeight;
	}

	// Runs after the DOM has been updated with the new lines, so scrollHeight
	// already accounts for them.
	$effect(() => {
		run.logLines.length;
		if (!logPre || !logDetails?.open || !logStick) return;
		logPre.scrollTop = logPre.scrollHeight;
	});

	// buzzdetect locks schema-defining settings (output classes) to
	// match an output folder's existing manifest, so a resumed run can't
	// silently write incompatible results into it — see buzzdetect_gui.py's
	// _apply_manifest_lock, which this mirrors. The model itself is never
	// forced to match; a mismatch is surfaced as an error instead (see
	// modelMismatch), since forcing it out from under the user is surprising.
	async function checkManifest() {
		if (!settings.value.dirOut) {
			manifest = null;
			return;
		}
		outKind = await invoke<PathKind>('path_kind', { path: settings.value.dirOut }).catch(
			() => 'dir' as const
		);
		// A .csv output keeps its manifest in the folder that holds it.
		const dirManifest = outputIsCsv(settings.value.dirOut, outKind)
			? parentDir(settings.value.dirOut)
			: settings.value.dirOut;
		dirOutExists = await invoke<boolean>('dir_exists', { path: dirManifest }).catch(() => true);
		try {
			manifest = await invoke<Manifest | null>('read_manifest', { dirOut: dirManifest });
		} catch {
			manifest = null;
		}
		if (!manifest || manifest.modelname !== settings.value.modelname) return;
		if (manifest.classes_out) settings.value.classesOut = manifest.classes_out;
		settings.value.fullQualityDecode = manifest.full_quality_decode;
		settings.value.gain = manifest.gain;
		settings.save();
	}

	// Where results go when the user hasn't chosen somewhere themselves. Has
	// to be an absolute path in a writable location: the engine resolves
	// relative paths against its own working directory, which in an installed
	// build is the read-only resource directory inside the app bundle.
	async function defaultDirOut(modelname: string): Promise<string> {
		return await join(await documentDir(), 'buzzdetect', modelname);
	}

	// Re-derive the class list whenever the model changes. dirOut is filled
	// with the per-model default when empty, and follows the model only while
	// it is still the previous model's default -- `from` is that previous
	// model, passed only for a change the user made in the picker (a past
	// run's settings bring their own dirOut). Either way the folder's
	// manifest is re-checked against the new model.
	async function onModelChange(from?: string) {
		if (!settings.value.modelname) {
			availableClasses = [];
			await checkManifest();
			return;
		}
		const name = settings.value.modelname;
		if (
			!settings.value.dirOut ||
			(from && from !== name && settings.value.dirOut === (await defaultDirOut(from)))
		) {
			settings.value.dirOut = await defaultDirOut(name);
		}
		modelBeforeChange = name;
		await checkManifest();
		try {
			const classes = await invoke<string[]>('get_model_classes', {
				modelname: settings.value.modelname
			});
			availableClasses = classes;
			// Keep only still-valid selections from a prior model; if that
			// leaves nothing selected (fresh install, fresh model, or the prior
			// selection no longer applies), default to just ins_buzz rather than
			// leaving the run blocked on an empty selection — falling back to
			// everything only if this model has no ins_buzz class at all.
			const kept = settings.value.classesOut.filter((c) => classes.includes(c));
			settings.value.classesOut =
				kept.length > 0 ? kept : classes.includes('ins_buzz') ? ['ins_buzz'] : [...classes];
		} catch {
			availableClasses = [];
		}
		settings.save();
	}

	// The model picker's value before its latest change; see onModelChange.
	let modelBeforeChange = settings.value.modelname;

	// What the picker offers. Disabled models (Models window) stay installed but
	// aren't listed -- except the selected one, when a past run's settings
	// chose it, so the picker names what will actually run.
	const models = $derived(
		installed.filter((m) => !m.disabled || m.name === settings.value.modelname)
	);

	const currentModel = $derived(models.find((m) => m.name === settings.value.modelname));
	// The model rules out every GPU provider this machine has, so a GPU worker
	// would only fall back to the CPU. Unknown providers (an empty list) don't
	// count as blocked. The stored GPU setting is left alone, so it comes back
	// on switching to a model that can use it.
	function gpuBlockedFor(model: ModelInfo | undefined) {
		return (
			!!gpu?.usable &&
			gpu.providers.length > 0 &&
			!!model &&
			gpu.providers.every((p) => model.exclude_providers?.includes(p))
		);
	}
	const gpuBlockedByModel = $derived(gpuBlockedFor(currentModel));

	// The number format a launch with these settings computes results in. The
	// engine decides the same thing (onnx.run_dtype) from the same inputs: a
	// GPU worker, fp16 asked for, a GPU it can use, and a model with an fp16
	// graph. A model whose has_fp16 isn't known yet counts as having one.
	function dtypeFor(s: Settings): 'fp16' | 'fp32' {
		const model = models.find((m) => m.name === s.modelname);
		return !!gpu?.usable &&
			!gpuBlockedFor(model) &&
			s.analyzersGpu > 0 &&
			s.gpuFp16 &&
			model?.has_fp16 !== false
			? 'fp16'
			: 'fp32';
	}
	const runDtype = $derived(dtypeFor(settings.value));
	// CPU workers only ever run fp32, so an fp16 run gets none: chunks go to
	// whichever worker is free, and the two precisions differ by ~0.02. The
	// stored CPU count is left alone, so it comes back with fp16 off.
	const cpuOffForFp16 = $derived(runDtype === 'fp16' && settings.value.analyzersCpu > 0);
	// Unlike the other locked settings this can't simply be set to match: an
	// fp16 folder needs a usable GPU, which this machine may not have. So it is
	// an error, like a model mismatch, and the engine refuses it too.
	const dtypeMismatch = $derived(
		manifestLocked && !!manifest?.inference_dtype && manifest.inference_dtype !== runDtype
	);
	const currentModelDescriptionHtml = $derived(
		currentModel?.description
			? DOMPurify.sanitize(marked.parseInline(currentModel.description, { async: false }))
			: ''
	);

	function openModels() {
		modelActionError = null;
		invoke('open_models', { modelname: settings.value.modelname }).catch(
			(e) => (modelActionError = String(e))
		);
	}

	// Catalog models not yet installed or ignored, plus updates: the View
	// Models button's badge. A failed catalog fetch just means no badge.
	let modelsBadge = $state(0);
	function refreshModelsBadge() {
		invoke<ModelsOverview>('models_overview', { refresh: false })
			.then((o) => (modelsBadge = o.models.filter((m) => m.notify).length))
			.catch(() => {});
	}

	// After the Models window changes something. Disabling the selected model
	// there moves the selection off it.
	async function reloadModels() {
		installed = await invoke<ModelInfo[]>('list_models');
		const current = installed.find((m) => m.name === settings.value.modelname);
		if (!current || current.disabled) {
			settings.value.modelname = installed.find((m) => !m.disabled)?.name ?? '';
		}
		await onModelChange(modelBeforeChange);
	}

	function onDirOutInput() {
		settings.value.dirOutTouched = true;
		settings.save();
		checkManifest();
	}

	async function browseDirAudio() {
		const dir = await open({ directory: true, defaultPath: settings.value.dirAudio || undefined });
		if (typeof dir === 'string') {
			settings.value.dirAudio = dir;
			settings.save();
		}
	}

	// The common formats the engine reads (soundfile's, plus its own drivers in
	// engine/src/stream/drivers/). Only the picker's filter: a typed path to
	// any other format still goes to the engine, which decides.
	const AUDIO_EXTENSIONS = ['wav', 'mp3', 'flac', 'ogg', 'aiff', 'caf', 'rf64', 'w64', 'm4a', 'mp4', 'mts', 'wma'];

	// One file instead of a folder: the engine then analyzes just it.
	async function browseFileAudio() {
		const file = await open({
			directory: false,
			multiple: false,
			defaultPath: settings.value.dirAudio || undefined,
			filters: [
				{ name: 'Audio', extensions: AUDIO_EXTENSIONS },
				{ name: 'All files', extensions: ['*'] }
			]
		});
		if (typeof file === 'string') {
			settings.value.dirAudio = file;
			settings.save();
		}
	}

	// Re-checked whenever the audio field changes, however it changed.
	$effect(() => {
		const path = settings.value.dirAudio;
		if (!path) {
			audioKind = 'dir';
			return;
		}
		invoke<PathKind>('path_kind', { path })
			.then((k) => {
				if (settings.value.dirAudio === path) audioKind = k;
			})
			.catch(() => {});
	});

	async function browseDirOut() {
		const dir = await open({ directory: true, defaultPath: settings.value.dirOut || undefined });
		if (typeof dir === 'string') {
			settings.value.dirOut = dir;
			onDirOutInput();
		}
	}

	function toggleClass(cls: string) {
		const set = new Set(settings.value.classesOut);
		if (set.has(cls)) set.delete(cls);
		else set.add(cls);
		settings.value.classesOut = [...set];
		settings.save();
	}

	function toggleAllClasses() {
		settings.value.classesOut =
			settings.value.classesOut.length === availableClasses.length ? [] : [...availableClasses];
		settings.save();
	}

	// Refill the settings from a past run (sent by the past-runs window).
	// dirOut counts as touched so the model change below doesn't swap it for
	// the per-model default.
	// A model that has since been deleted leaves the picker blank; Launch
	// waits for one to be chosen. A disabled one is still installed, so it's used.
	async function useHistorySettings(h: HistorySettings) {
		if (panelLocked) return;
		installed = await invoke<ModelInfo[]>('list_models').catch(() => installed);
		const v = settings.value;
		v.modelname = installed.some((m) => m.name === h.modelname) ? h.modelname : '';
		if (h.dir_audio) v.dirAudio = h.dir_audio;
		if (h.dir_out) {
			v.dirOut = h.dir_out;
			v.dirOutTouched = true;
		}
		if (h.classes_out) v.classesOut = h.classes_out;
		if (h.chunklength !== undefined) v.chunklength = h.chunklength;
		if (h.analyzers_cpu !== undefined) v.analyzersCpu = h.analyzers_cpu;
		// A run recorded on a machine with a GPU shouldn't ask for one that isn't here.
		if (h.analyzers_gpu !== undefined) v.analyzersGpu = gpu?.usable ? h.analyzers_gpu : 0;
		if (h.gpu_fp16 !== undefined) v.gpuFp16 = h.gpu_fp16;
		if (h.n_streamers !== undefined) v.nStreamers = h.n_streamers;
		if (h.stream_buffer_depth !== undefined) v.streamBufferDepth = h.stream_buffer_depth;
		if (h.verbosity_print) v.verbosityPrint = h.verbosity_print;
		if (h.verbosity_log) v.verbosityLog = h.verbosity_log;
		if (h.log_progress !== undefined) v.logProgress = h.log_progress;
		if (h.benchmark !== undefined) v.benchmark = h.benchmark;
		if (h.full_quality_decode !== undefined) v.fullQualityDecode = h.full_quality_decode;
		if (h.gain !== undefined) v.gain = h.gain;
		if (h.include_hidden_dirs !== undefined) v.includeHiddenDirs = h.include_hidden_dirs;
		if (h.low_priority !== undefined) v.lowPriority = h.low_priority;
		settings.save();
		await onModelChange();
	}

	function launchSettings(s: Settings = settings.value) {
		return {
			modelname: s.modelname,
			dir_audio: s.dirAudio,
			dir_out: s.dirOut,
			classes_out: s.classesOut,
			chunklength: s.chunklength,
			// A GPU worker on a model that can't use the GPU would only run on the
			// CPU, so ask for CPU workers instead.
			analyzers_cpu:
				dtypeFor(s) === 'fp16'
					? 0
					: gpuBlockedByModel && s.analyzersGpu > 0
						? Math.max(s.analyzersCpu, 1)
						: s.analyzersCpu,
			analyzers_gpu: gpuBlockedByModel ? 0 : s.analyzersGpu,
			gpu_fp16: s.gpuFp16,
			n_streamers: s.nStreamers,
			stream_buffer_depth: s.streamBufferDepth,
			verbosity_print: s.verbosityPrint,
			verbosity_log: s.verbosityLog,
			log_progress: s.logProgress,
			benchmark: s.benchmark,
			full_quality_decode: s.fullQualityDecode,
			gain: s.gain,
			include_hidden_dirs: s.includeHiddenDirs,
			low_priority: s.lowPriority
		};
	}

	const launchKey = $derived(JSON.stringify(launchSettings()));
	// A run the user stopped can be picked up again, but only as it was:
	// change anything and it is a new launch.
	const canRestart = $derived(run.stopped && run.cancelled && startedKey === launchKey);

	function openHistory() {
		invoke('open_history').catch((e) => (startError = String(e)));
	}

	async function start() {
		startError = null;
		if (settings.value.classesOut.length === 0) {
			startError = 'Select at least one class to output.';
			return;
		}
		await launch(settings.value);
	}

	// Resolves to whether the engine was started.
	async function launch(s: Settings): Promise<boolean> {
		pending = [];
		run.reset();
		hasStarted = true;
		hasAutoExpanded = false;
		expanded.clear();
		filesVisible = true;
		startedKey = JSON.stringify(launchSettings(s));
		try {
			await invoke('start_analysis', { settings: launchSettings(s) });
			return true;
		} catch (e) {
			startError = String(e);
			run.stop(startError);
			return false;
		}
	}

	// --- Run queue ---------------------------------------------------------

	const busy = $derived(run.running || run.stopping);
	// The panel is frozen while it shows a run that has started (or finished),
	// and during a run launched on its own. During a queued run with nothing
	// selected it shows the user's own settings, free to edit and queue more.
	const panelLocked = $derived(
		queue.selected ? !isEditable(queue.selected) : busy && !queue.current
	);
	// An emptied number input binds as null, which isFinite also refuses.
	const gainValid = $derived(Number.isFinite(settings.value.gain) && settings.value.gain > 0);
	const draftValid = $derived(
		!!settings.value.dirAudio &&
			!outError &&
			!!settings.value.modelname &&
			settings.value.classesOut.length > 0 &&
			gainValid &&
			!modelMismatch &&
			!dtypeMismatch
	);

	// Edits to a selected, still-editable queued run land in its queue entry.
	// Only settings.value may be tracked here. queue.save() snapshots every
	// item, so tracked it would subscribe this effect to the item.settings it
	// has just written, and the effect would re-run itself until Svelte gave up
	// with effect_update_depth_exceeded -- which also abandons the batch the
	// page's own render effects were in, freezing the whole UI.
	$effect(() => {
		const snap = $state.snapshot(settings.value) as Settings;
		untrack(() => {
			const item = queue.selected;
			if (!item || !isEditable(item)) return;
			item.settings = snap;
			queue.save();
		});
	});

	async function selectQueued(id: number) {
		if (queue.selectedId === id) return deselectQueued();
		const item = queue.items.find((i) => i.id === id);
		if (!item) return;
		if (queue.selectedId === null) settings.draft = $state.snapshot(settings.value) as Settings;
		queue.selectedId = id;
		settings.value = structuredClone($state.snapshot(item.settings)) as Settings;
		modelBeforeChange = settings.value.modelname;
		await onModelChange();
	}

	async function deselectQueued() {
		if (queue.selectedId === null) return;
		queue.selectedId = null;
		if (settings.draft) settings.value = settings.draft;
		settings.draft = null;
		modelBeforeChange = settings.value.modelname;
		settings.save();
		await onModelChange();
	}

	async function removeQueued(id: number) {
		if (queue.selectedId === id) await deselectQueued();
		queue.remove(id);
	}

	async function addToQueue() {
		startError = null;
		if (busy && !queue.current) {
			// A run launched on its own becomes the head of the queue, and the
			// new entry starts as a copy of it, opened for editing.
			const head = queue.add($state.snapshot(settings.value) as Settings, 'running');
			queue.active = true;
			queue.save();
			const copy = queue.add(head.settings);
			await selectQueued(copy.id);
			return;
		}
		queue.add($state.snapshot(settings.value) as Settings);
	}

	async function runQueue() {
		startError = null;
		queue.active = true;
		queue.save();
		await startQueued(queue.next());
	}

	// Starts `item`, or, if the engine refuses it, marks it errored and moves
	// on to the next. An error never stops the queue; only Stop does.
	async function startQueued(item: QueueItem | undefined) {
		while (item && queue.active) {
			queue.setStatus(item.id, 'running');
			if (await launch(item.settings)) return;
			queue.finish(item.id, {
				status: 'error',
				weights: null,
				summary: null,
				error: startError
			});
			item = queue.next(item.id);
		}
		queue.active = false;
		queue.save();
	}

	// Set while the running item is being stopped on purpose to move on to the
	// next one, as opposed to Stop Queue, which ends the whole batch.
	let skipping = false;
	let confirmSkip = $state(false);

	async function skipCurrent() {
		confirmSkip = false;
		if (!queue.current || run.stopping) return;
		skipping = true;
		await cancel();
	}

	function finishQueueItem(cancelled: boolean) {
		const item = queue.current;
		if (!item) return;
		const skipped = skipping;
		skipping = false;
		// The run the modal asked about is over; don't let it skip the next one.
		confirmSkip = false;
		const t = run.tree;
		const status: QueueStatus = run.error ? 'error' : cancelled ? 'stopped' : 'done';
		queue.finish(item.id, {
			status,
			weights: {
				totalSeconds: t.totalSeconds,
				priorSeconds: t.priorSeconds,
				doneSeconds: t.doneSeconds,
				activeSeconds: t.activeSeconds
			},
			summary: run.summary,
			error: run.error
		});
		if (cancelled && !skipped) {
			queue.active = false;
			queue.save();
			return;
		}
		if (queue.active) startQueued(queue.next(item.id));
	}

	const QUEUE_STATUS_LABELS: Record<QueueStatus, string> = {
		pending: 'Queued',
		running: 'Running',
		done: 'Done',
		stopped: 'Stopped',
		error: 'Error'
	};

	const EMPTY_WEIGHTS = { totalSeconds: 0, priorSeconds: 0, doneSeconds: 0, activeSeconds: 0 };

	const selectedIndex = $derived(queue.items.findIndex((i) => i.id === queue.selectedId));

	async function stopQueue() {
		if (!run.stopping) skipping = false;
		await cancel();
	}

	async function cancel() {
		// A second click, while it's already winding down, kills it outright.
		if (run.stopping) {
			try {
				await invoke('kill_analysis');
			} catch (e) {
				run.stop(String(e));
			}
			return;
		}
		// Only marks the run as stopping. run.stop() is left to the engine-exit
		// listener, so the UI stays locked until the engine has actually gone
		// rather than while it's still analysing in the background.
		run.beginStop();
		try {
			await invoke('cancel_analysis');
		} catch (e) {
			run.stop(String(e));
		}
	}

	function allDirPaths(): string[] {
		const all: string[] = [];
		const walk = (d: TreeDir) => {
			all.push(d.path);
			d.dirs.forEach(walk);
		};
		tree.dirs.forEach(walk);
		return all;
	}

	// Cycles collapsed -> folders expanded (files hidden) -> files also shown
	// -> back to collapsed. The label always names what the next click does.
	const treeState = $derived.by(() => {
		const all = allDirPaths();
		const allOpen = all.length > 0 && all.every((p) => expanded.has(p));
		if (!allOpen) return 'collapsed';
		return filesVisible ? 'files' : 'folders';
	});

	const expandLabel = $derived(
		{ collapsed: 'Expand all folders', folders: 'Expand all files', files: 'Collapse all' }[treeState]
	);

	function cycleExpand() {
		if (treeState === 'collapsed') {
			allDirPaths().forEach((p) => expanded.add(p));
			filesVisible = false;
		} else if (treeState === 'folders') {
			filesVisible = true;
		} else {
			expanded.clear();
			filesVisible = true;
		}
	}

	// Rounds down so a run only shows 100%/a checkmark once truly finished,
	// never early from rounding (e.g. 99.98% should read 99%, not 100%).
	function pct(done: number, total: number): number {
		if (total <= 0) return 0;
		return Math.min(100, Math.floor((done / total) * 100));
	}

	async function resetDirOut() {
		if (!settings.value.modelname) return;
		settings.value.dirOutTouched = false;
		settings.value.dirOut = await defaultDirOut(settings.value.modelname);
		await checkManifest();
		settings.save();
	}

	const tree = $derived(run.tree);
	// Tauri's WKWebView doesn't render native `title` tooltips on hover, so
	// `[data-tooltip]` elements are shown via this single fixed-position
	// tooltip instead. Fixed positioning (rather than a CSS ::after anchored
	// to the element) is required so the tooltip can escape the settings
	// panel's `overflow-x: hidden`, which would otherwise clip it.
	let tooltipText = $state<string | null>(null);
	let tooltipX = $state(0);
	let tooltipY = $state(0);
	let tooltipMaxWidth = $state(352);

	function showTooltip(e: Event) {
		const target = (e.target as HTMLElement).closest<HTMLElement>('[data-tooltip]');
		if (!target) return;
		const text = target.getAttribute('data-tooltip');
		if (!text) return;
		const rect = target.getBoundingClientRect();
		tooltipText = text;
		// Anchored to the icon's left edge (not centered) so the tooltip never
		// needs to spill past the left edge of the window; `tooltipMaxWidth`
		// shrinks to whatever room remains so it can't overflow the right
		// edge either.
		tooltipX = Math.max(rect.left, 12);
		tooltipY = rect.top - 6;
		tooltipMaxWidth = Math.min(352, window.innerWidth - tooltipX - 12);
	}

	function hideTooltip(e: Event) {
		const related = (e as FocusEvent).relatedTarget as HTMLElement | null;
		if (related?.closest('[data-tooltip]')) return;
		tooltipText = null;
	}
</script>

<!-- svelte-ignore a11y_mouse_events_have_key_events -->
<main class="app" onmouseover={showTooltip} onmouseout={hideTooltip} onfocusin={showTooltip} onfocusout={hideTooltip}>
{#if tooltipText}
	<div
		class="tooltip-popup"
		style="left: {tooltipX}px; top: {tooltipY}px; max-width: {tooltipMaxWidth}px;"
	>{tooltipText}</div>
{/if}
<div
	class="panels"
	style="grid-template-columns: {settingsWidth}px 6px 1fr{queue.items.length > 0 ? ' 240px' : ''}"
>
	<section class="settings">
		<div class="settings-head">
			<h2>
				{#if queue.selected}
					Queued run {selectedIndex + 1}
				{:else}
					Settings
				{/if}
			</h2>
			{#if queue.selected}
				<button type="button" class="back-btn" onclick={deselectQueued}>Done</button>
			{/if}
		</div>
		{#if queue.selected && !isEditable(queue.selected)}
			<p class="hint frozen-hint">
				{queue.selected.status === 'running' ? 'This run has started' : 'This run has finished'}; its
				settings can't be changed.
			</p>
		{/if}
		<div class="settings-body">
			<!-- Kept outside settings-fields: View Models must stay usable during a
			     run (the model page is read-only) even though the model can't be changed. -->
			<!-- for= rather than nesting alone: the Info button is the label's first
			     labelable descendant, so without it a click on "Model" would press it. -->
			<label class:field-error={modelMismatch || !settings.value.modelname} for="model-select">
				<span class="label-text">Model <span class="qmark" data-tooltip="Select a model to use for analysis.">?</span>
					<button type="button" class="models-btn" onclick={openModels}
						>View Models{#if modelsBadge > 0}<span
								class="models-badge"
								aria-label="{modelsBadge} new"
							></span>{/if}</button
					></span>
				<span class="model-row">
					<select
						id="model-select"
						disabled={panelLocked}
						bind:value={settings.value.modelname}
						onchange={() => {
							onModelChange(modelBeforeChange);
							settings.save();
						}}
					>
						{#if !settings.value.modelname}
							<option value="" disabled>Select a model</option>
						{/if}
						{#each models as m}
							<option value={m.name}>{m.name}</option>
						{/each}
					</select>
				</span>
				{#if currentModelDescriptionHtml}
					<span class="model-description">{@html currentModelDescriptionHtml}</span>
				{/if}
				{#if modelActionError}
					<span class="error">{modelActionError}</span>
				{/if}
			</label>
			<fieldset class="settings-fields" disabled={panelLocked}>
		<label class:field-error={!settings.value.dirAudio}>
			<span class="label-text">Audio directory or file <span class="qmark" data-tooltip="Input folder containing audio files to analyze, or a single audio file.">?</span></span>
			<span class="path-row">
				<PathField
					bind:value={settings.value.dirAudio}
					oninput={() => settings.save()}
					placeholder="/path/to/audio_in"
				/>
				<button type="button" onclick={browseDirAudio}>Browse…</button>
				<button type="button" onclick={browseFileAudio}>File…</button>
			</span>
			{#if settings.value.dirAudio && audioKind === 'file'}
				<span class="found-hint">Single file: only this file will be analyzed.</span>
			{/if}
		</label>
		<label class:field-error={modelMismatch || !settings.value.dirOut || !!outError}>
			<span class="label-text">Output directory <span class="qmark" data-tooltip="Output folder for analysis results. For a single audio file, this can also be a .csv file to write the results to; given a folder, they go to <folder>/<file name>_buzzdetect.csv.">?</span></span>
			<span class="path-row">
				<PathField bind:value={settings.value.dirOut} oninput={onDirOutInput} />
				<button type="button" onclick={browseDirOut}>Browse…</button>
				<button
					type="button"
					class="icon-btn"
					data-tooltip="Reset to the model's default output folder"
					onclick={resetDirOut}
					aria-label="Reset output directory"
				>
					<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
						<path d="M3 11.5 12 4l9 7.5" stroke-linecap="round" stroke-linejoin="round" />
						<path d="M5.5 10v9a1 1 0 0 0 1 1H9a1 1 0 0 0 1-1v-4a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v4a1 1 0 0 0 1 1h2.5a1 1 0 0 0 1-1v-9" stroke-linecap="round" stroke-linejoin="round" />
					</svg>
				</button>
			</span>
			{#if outError}
				<span class="error">{outError}</span>
			{:else if settings.value.dirOut && !dirOutExists}
				<span class="found-hint">{outCsv ? 'The folder for this file' : 'Output directory'} does not exist yet. It will be created upon analysis.</span>
			{:else if manifest && !modelMismatch}
				<span class="found-hint">Previous settings found in output folder</span>
			{/if}
		</label>

		<fieldset class:field-error={settings.value.classesOut.length === 0}>
			<legend class:locked={manifestLocked}>
				<span class="legend-text">
					Classes out
					{#if manifestLocked}
						<span class="lock-icon" data-tooltip="Locked to match existing results in this output folder">
							<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2">
								<rect x="5" y="11" width="14" height="9" rx="1.5" />
								<path d="M8 11V7a4 4 0 0 1 8 0v4" stroke-linecap="round" />
							</svg>
						</span>
					{/if}
				</span>
				<button
					type="button"
					class="toggle-all"
					disabled={manifestLocked}
					onclick={toggleAllClasses}
					>{availableClasses.length > 0 && settings.value.classesOut.length === availableClasses.length
						? 'Select None'
						: 'Select All'}</button
				>
			</legend>
			<div class="classes">
				{#each availableClasses as cls}
					<label class="checkbox" class:locked={manifestLocked}>
						<input
							type="checkbox"
							disabled={manifestLocked}
							checked={settings.value.classesOut.includes(cls)}
							onchange={() => toggleClass(cls)}
						/>
						{cls}
					</label>
				{/each}
			</div>
		</fieldset>

		<details class="advanced">
			<summary>Advanced settings</summary>

			<label>
				<span class="label-text">Chunk length (s) <span class="qmark" data-tooltip="The length of each chunk in seconds.">?</span></span>
				<input type="number" min="1" bind:value={settings.value.chunklength} oninput={() => settings.save()} />
			</label>
			<label>
				<span class="label-text">
					CPU analyzers
					<span
						class="qmark"
						data-tooltip="The number of CPU-based workers to launch.
Usually, 1 worker will efficiently use your system's resources, but try adding more."
					>
						?
					</span>
				</span>
				{#if cpuOffForFp16}
					<input type="number" value="0" disabled />
				{:else}
					<input type="number" min="0" bind:value={settings.value.analyzersCpu} oninput={() => settings.save()} />
				{/if}
			</label>
			{#if cpuOffForFp16}
				<p class="hint">
					CPU analyzers are off while reduced precision is on. They always run at full precision,
					and one run shouldn't mix the two.
				</p>
			{/if}
			{#if gpu === null}
				<p class="hint checking">
					<span class="spinner" aria-hidden="true"></span>
					Checking this machine for a usable GPU&hellip;
				</p>
			{:else if gpu.supported}
			<label>
				<span class="label-text">
					GPU analyzers
					<span
						class="qmark"
						data-tooltip="The number of GPU-based workers to launch.
If you're using GPU, you probably don't want any CPU analyzers."
					>
						?
					</span>
				</span>
				<input
					type="number"
					min="0"
					disabled={!gpu.usable || gpuBlockedByModel}
					bind:value={settings.value.analyzersGpu}
					oninput={() => settings.save()}
				/>
			</label>

			{#if !gpu.usable && gpu.detail}
				<p class="hint warn">{gpu.detail}</p>
			{:else if gpuBlockedByModel}
				<p class="hint">This model can't run on this machine's GPU; it will run on the CPU.</p>
			{/if}

			<label class="checkbox-setting">
				<input
					type="checkbox"
					disabled={!gpu.usable || gpuBlockedByModel || currentModel?.has_fp16 === false}
					checked={!gpuBlockedByModel && currentModel?.has_fp16 !== false && settings.value.gpuFp16}
					onchange={(e) => {
						settings.value.gpuFp16 = e.currentTarget.checked;
						settings.value.gpuFp16Touched = true;
						settings.save();
					}}
				/>
				<span class="label-text">
					Reduced precision (fp16)
					<span
						class="qmark"
						data-tooltip="Runs the model at half precision on the GPU. On Apple silicon this uses the Neural Engine and is about twice as fast; on NVIDIA it is usually faster on RTX cards (which have tensor cores) and can be slower on older ones. Either way it shifts results by roughly 0.015 against a full-precision run.
Results from a reduced-precision run are not directly comparable with full-precision ones near a detection threshold."
					>
						?
					</span>
				</span>
			</label>
			{#if gpu.usable && !gpuBlockedByModel && currentModel?.has_fp16 === false}
				<p class="hint">This model has no reduced-precision graph; it will run at full precision.</p>
			{/if}
			{/if}
			<label>
				<span class="label-text">
					Concurrent streamers
					<span
						class="qmark"
						data-tooltip="How many parallel audio streamers should be launched?
If you run into buffer bottlenecks, try increasing this number.
Leave blank for automatic assignment."
					>
						?
					</span>
				</span>
				<input
					type="number"
					min="1"
					value={settings.value.nStreamers ?? ''}
					oninput={(e) => {
						const v = (e.target as HTMLInputElement).value;
						settings.value.nStreamers = v === '' ? null : Number(v);
						settings.save();
					}}
					placeholder="auto"
				/>
			</label>
			<label>
				<span class="label-text">
					Stream buffer depth
					<span
						class="qmark"
						data-tooltip="How many audio chunks should be buffered in memory?
Leave blank for automatic assignment."
					>
						?
					</span>
				</span>
				<input
					type="number"
					min="1"
					value={settings.value.streamBufferDepth ?? ''}
					oninput={(e) => {
						const v = (e.target as HTMLInputElement).value;
						settings.value.streamBufferDepth = v === '' ? null : Number(v);
						settings.save();
					}}
					placeholder="auto"
				/>
			</label>
			<label>
				<span class="label-text">Console verbosity <span class="qmark" data-tooltip="How verbose should the console output be?">?</span></span>
				<select bind:value={settings.value.verbosityPrint} onchange={() => settings.save()}>
					{#each LOGLEVELS as lvl}
						<option value={lvl}>{lvl}</option>
					{/each}
				</select>
			</label>
			<label>
				<span class="label-text">Log file verbosity <span class="qmark" data-tooltip="How verbose should the log file output be?">?</span></span>
				<select bind:value={settings.value.verbosityLog} onchange={() => settings.save()}>
					{#each LOGLEVELS as lvl}
						<option value={lvl}>{lvl}</option>
					{/each}
				</select>
			</label>
			<label class="checkbox">
				<input type="checkbox" bind:checked={settings.value.lowPriority} onchange={() => settings.save()} />
				Low priority
				<span
					class="qmark"
					data-tooltip="Give other programs first claim on the CPU, so the computer stays responsive while an analysis runs.
On an otherwise idle computer the analysis runs at the same speed. GPU work is not affected."
				>
					?
				</span>
			</label>
			<label class="checkbox">
				<input type="checkbox" bind:checked={settings.value.includeHiddenDirs} onchange={() => settings.save()} />
				Search hidden folders
				<span
					class="qmark"
					data-tooltip="Also look for audio in folders whose names start with a dot.
These are usually system folders (e.g., .Trashes on a memory card), so they are skipped by default."
				>
					?
				</span>
			</label>
			<label class="checkbox">
				<input type="checkbox" bind:checked={settings.value.logProgress} onchange={() => settings.save()} />
				Log progress statements to file
				<span
					class="qmark"
					data-tooltip="Should progress statements (e.g., reports from analyzers) be written to the log file?
Can produce very large log files."
				>
					?
				</span>
			</label>
			<label class="checkbox">
				<input type="checkbox" bind:checked={settings.value.benchmark} onchange={() => settings.save()} />
				Save benchmarks to log
				<span
					class="qmark"
					data-tooltip="Write how long each stage (reading, resampling, waiting, inference, writing) takes for every chunk, plus a summary at the end of the run.
Adds several lines per chunk to the log file."
				>
					?
				</span>
			</label>
			<label class="checkbox" class:locked={manifestLocked}>
				<input
					type="checkbox"
					disabled={manifestLocked}
					bind:checked={settings.value.fullQualityDecode}
					onchange={() => settings.save()}
				/>
				Full quality decoding
				<span
					class="qmark"
					data-tooltip="Resample audio to the model's sample rate with the slower, more accurate filter.
The default is about 3x cheaper to resample and adequate for detection, but activations differ slightly between the two.
Locked once an output folder has results, since mixing the two in one folder would make them inconsistent."
				>
					?
				</span>
			</label>
			<label class:locked={manifestLocked}>
				<span class="label-text">
					Gain
					<span
						class="qmark"
						data-tooltip="Multiplies the audio's amplitude before analysis, without changing the source files.
0.5 halves the volume, 4 quadruples it; 1 leaves it unchanged.
Locked once an output folder has results, since results at different gains aren't comparable."
					>
						?
					</span>
				</span>
				<input
					type="number"
					min="0"
					step="any"
					disabled={manifestLocked}
					bind:value={settings.value.gain}
					oninput={() => settings.save()}
				/>
			</label>
		</details>

		</fieldset>
		</div>

		<div class="settings-actions">
			<div class="action-row">
				<button type="button" class="history-btn" onclick={openHistory}>History</button>
				{#if !queue.selected}
					<button
						type="button"
						class="queue-btn"
						onclick={addToQueue}
						disabled={!draftValid}>Add to Queue</button
					>
				{/if}
				{#if busy}
					<button class="danger" onclick={stopQueue}>
						{run.stopping ? 'Force Stop' : queue.items.length > 0 ? 'Stop Queue' : 'Stop Analysis'}
					</button>
				{:else if queue.hasRunnable}
					<button onclick={runQueue}>Run Queue</button>
				{:else}
					<button onclick={start} disabled={!draftValid}
						>{canRestart ? 'Restart Analysis' : 'Launch Analysis'}</button
					>
				{/if}
			</div>
			{#if !panelLocked}
				{#if modelMismatch}
					<p class="error">
						Results have already been written to this output folder with model "{manifest?.modelname}".
						Select that model to continue, or choose a different output folder.
					</p>
				{/if}
				{#if dtypeMismatch}
					<p class="error">
						{#if manifest?.inference_dtype === 'fp16'}
							Results in this output folder were computed at reduced precision (fp16). To add to
							them, use GPU analyzers with reduced precision on, or choose a different output folder.
						{:else}
							Results in this output folder were computed at full precision (fp32). To add to them,
							turn off reduced precision, or choose a different output folder.
						{/if}
					</p>
				{/if}
				{#if settings.value.classesOut.length === 0}
					<p class="error">Select at least one class to output.</p>
				{/if}
				{#if !gainValid}
					<p class="error">Gain must be a number greater than 0.</p>
				{/if}
				{#if !settings.value.dirAudio || !settings.value.dirOut}
					<p class="hint">Set audio and output directories to begin.</p>
				{/if}
				{#if startError}
					<p class="error">{startError}</p>
				{/if}
			{/if}
		</div>
	</section>

	<div
		class="resize-handle"
		role="separator"
		aria-orientation="vertical"
		onpointerdown={startResize}
		onpointermove={onResize}
		onpointerup={stopResize}
	></div>

	<section class="run">
		<div class="header">
			<h2>
				{#if run.stopping}
					Stopping<span class="ellipsis" aria-hidden="true"></span>
				{:else if run.running}
					<!-- The startup stages can each sit for many seconds (see
					     progress.svelte.ts); the animated dots are what says the
					     app hasn't hung while a stage that can't report finer
					     progress runs. -->
					{run.stageLabel.replace(/…$/, '')}<span class="ellipsis" aria-hidden="true"
					></span>
				{:else if run.stopped}
					{#if run.error}Error — see log{:else if run.cancelled}Stopped{:else if run.noAudio}<span class="no-audio">No audio found</span>{:else}Analysis complete!{/if}
				{:else}
					Ready
				{/if}
			</h2>
		</div>
		{#if hasStarted}
			{#if run.running}
				{@const s = run.stats}
				<!-- Stacked rows with a fixed-width label column: values change
				     length constantly, so nothing may share a line with them. -->
				<dl class="stats">
					<!-- Rate and ETA are kept in place with a placeholder until the
					     first samples land, so the rows don't jump once they do. -->
					<dt>Rate:</dt>
					<dd>{s.rate > 0 ? `${s.rate.toFixed(1)}x realtime` : '—'}</dd>
					<dt>Audio remaining:</dt>
					<dd>{formatDuration(s.remainingSeconds)}</dd>
					<dt>ETA:</dt>
					<dd>{s.etaSeconds === null ? '—' : formatDuration(s.etaSeconds)}</dd>
				</dl>
			{:else if run.summary}
				{@const sum = run.summary}
				{@const runtimeStr = sum.runtimeSeconds < 10 && sum.runtimeSeconds > 0
					? `${sum.runtimeSeconds.toFixed(1)}s`
					: formatDuration(sum.runtimeSeconds)}
				<p class="summary">
					Analyzed {formatDuration(sum.audioSeconds)} of audio in {runtimeStr} ({sum.rate.toFixed(1)}x)
				</p>
			{/if}
		{/if}
		{#if run.error}
			<p class="error">{run.error}</p>
		{/if}
		<ProgressBar weights={tree} provisional={!run.denominatorFinal} large />

		<div class="tree-panel">
			<div class="tree">
				{#if filesVisible}
					<FileRows files={tree.files} depth={0} {pct} />
				{/if}
				{#each tree.dirs as d (d.path)}
					<DirRow node={d} depth={0} {expanded} {filesVisible} {pct} />
				{/each}
			</div>
			<div class="tree-toolbar">
				<button type="button" onclick={cycleExpand}>
					{#if treeState === 'files'}
						<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2">
							<path d="M6 10 12 5l6 5" stroke-linecap="round" stroke-linejoin="round" />
							<path d="M6 17 12 12l6 5" stroke-linecap="round" stroke-linejoin="round" />
						</svg>
					{:else}
						<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2">
							<path d="M6 7 12 12l6-5" stroke-linecap="round" stroke-linejoin="round" />
							<path d="M6 14 12 19l6-5" stroke-linecap="round" stroke-linejoin="round" />
						</svg>
					{/if}
					{expandLabel}
				</button>
			</div>
		</div>

		<div class="log-wrap">
			<details class="log" bind:this={logDetails} ontoggle={scrollLogToBottom}>
				<summary>Log ({run.logLines.length})</summary>
				<pre bind:this={logPre} onscroll={onLogScroll}>{run.logLines.join('\n')}</pre>
			</details>
			{#if appVersion}
				<div class="version-box">
					<span class="version" class:outdated={newVersion}>v{appVersion}</span>
					{#if newVersion}
						<a
							class="update-link"
							href={RELEASES_URL}
							onclick={(e) => {
								e.preventDefault();
								openUrl(RELEASES_URL);
							}}>New version available!</a
						>
						{#if canInstall && !(run.running || run.stopping)}
							<button class="update-install" onclick={installUpdate} disabled={installing}>
								{installing ? 'Installing…' : 'Install and restart'}
							</button>
						{/if}
						{#if installError}<span class="update-error" title={installError}>{installError}</span>{/if}
					{/if}
				</div>
			{/if}
		</div>
	</section>

	{#if queue.items.length > 0}
		<section class="queue">
			<h2>Queue</h2>
			<ol class="queue-list">
				{#each queue.items as item, i (item.id)}
					<li
						class="queue-item"
						class:selected={item.id === queue.selectedId}
						class:running={item.status === 'running'}
					>
						<button type="button" class="queue-select" onclick={() => selectQueued(item.id)}>
							<span class="queue-title">
								<span class="queue-num">{i + 1}.</span>
								{baseName(item.settings.dirAudio) || '(no audio folder)'}
							</span>
							<span class="queue-meta">
								<span class="queue-status status-{item.status}"
									>{QUEUE_STATUS_LABELS[item.status]}</span
								>
								· {item.settings.modelname}
							</span>
							{#if item.status === 'running'}
								<ProgressBar weights={tree} provisional={!run.denominatorFinal} />
							{:else}
								<ProgressBar weights={item.weights ?? EMPTY_WEIGHTS} />
							{/if}
							{#if item.status === 'done' && item.summary}
								<span class="queue-meta">{formatDuration(item.summary.audioSeconds)} analyzed</span>
							{:else if item.status === 'error' && item.error}
								<span class="queue-meta error">{item.error}</span>
							{/if}
						</button>
						{#if item.status !== 'running'}
							<button
								type="button"
								class="queue-delete"
								aria-label="Remove from queue"
								onclick={() => removeQueued(item.id)}>×</button
							>
						{:else if !run.stopping}
							<button
								type="button"
								class="queue-delete"
								aria-label="Skip current run"
								onclick={() => (confirmSkip = true)}>×</button
							>
						{/if}
					</li>
				{/each}
			</ol>
		</section>
	{/if}
</div>

{#if confirmSkip}
	<div class="modal-backdrop" role="presentation" onclick={() => (confirmSkip = false)}>
		<div
			class="modal"
			role="dialog"
			aria-modal="true"
			aria-labelledby="skip-title"
			tabindex="-1"
			onclick={(e) => e.stopPropagation()}
			onkeydown={(e) => e.key === 'Escape' && (confirmSkip = false)}
		>
			<h2 id="skip-title">Skip Current Run</h2>
			<p>
				Are you sure you want to stop the current run? This will leave partial files and proceed
				to the next queue item.
			</p>
			<div class="modal-actions">
				<button type="button" onclick={() => (confirmSkip = false)}>Cancel</button>
				<button type="button" class="danger" onclick={skipCurrent}>Stop Run</button>
			</div>
		</div>
	</div>
{/if}
</main>

<style>
	:root {
		font-family: Inter, Avenir, Helvetica, Arial, sans-serif;
		color-scheme: light dark;
	}

	:global(html),
	:global(body) {
		margin: 0;
		overflow-x: hidden;
	}

	.app {
		display: flex;
		flex-direction: column;
		gap: 1rem;
		padding: 1.5rem;
		height: 100vh;
		box-sizing: border-box;
		overflow: hidden;
	}

	.panels {
		display: grid;
		gap: 0;
		flex: 1;
		min-height: 0;
	}

	.settings {
		display: flex;
		flex-direction: column;
		height: 100%;
		min-height: 0;
		min-width: 0;
		padding-right: 1rem;
		box-sizing: border-box;
	}

	.settings-head {
		display: flex;
		align-items: baseline;
		gap: 0.5rem;
		margin: 0 0 0.5rem 0;
		flex-shrink: 0;
	}

	.settings h2 {
		margin: 0;
	}

	.back-btn {
		margin-left: auto;
		padding: 0.15rem 0.6rem;
		font-size: 0.8rem;
	}

	.frozen-hint {
		margin: 0 0 0.5rem;
		flex-shrink: 0;
	}

	.queue {
		display: flex;
		flex-direction: column;
		min-height: 0;
		min-width: 0;
		margin-left: 1rem;
		padding-left: 1rem;
		border-left: 2px solid rgba(127, 127, 127, 0.3);
	}

	.queue h2 {
		margin: 0 0 0.5rem 0;
		flex-shrink: 0;
	}

	.queue-list {
		list-style: none;
		margin: 0;
		padding: 0;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}

	.queue-item {
		position: relative;
	}

	.queue-select {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		width: 100%;
		text-align: left;
		background: transparent;
	}

	.queue-item.selected .queue-select {
		border-color: #4c8dff;
		background: rgba(76, 141, 255, 0.1);
	}

	.queue-title {
		font-size: 0.85rem;
		font-weight: 600;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		padding-right: 1.2rem;
	}

	.queue-num {
		opacity: 0.5;
		font-weight: 400;
	}

	.queue-meta {
		font-size: 0.75rem;
		opacity: 0.7;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.queue-meta.error {
		opacity: 1;
	}

	.status-running {
		color: #4c8dff;
	}

	.status-done {
		color: #4caf50;
	}

	.status-stopped {
		color: #c98a2b;
	}

	.status-error {
		color: #d33;
	}

	.queue-delete {
		position: absolute;
		top: 0.25rem;
		right: 0.25rem;
		padding: 0 0.35rem;
		line-height: 1.2;
		font-size: 0.9rem;
		opacity: 0;
		background: transparent;
		border-color: transparent;
	}

	.queue-item:hover .queue-delete,
	.queue-delete:focus-visible {
		opacity: 0.8;
	}

	.queue-delete:hover {
		opacity: 1;
		color: #d33;
	}

	.modal-backdrop {
		position: fixed;
		inset: 0;
		background: rgba(0, 0, 0, 0.45);
		display: flex;
		align-items: center;
		justify-content: center;
		z-index: 100;
	}

	.modal {
		background: Canvas;
		color: CanvasText;
		border: 1px solid rgba(127, 127, 127, 0.4);
		border-radius: 8px;
		padding: 1.25rem;
		max-width: 26rem;
	}

	.modal h2 {
		margin: 0 0 0.5rem 0;
	}

	.modal p {
		margin: 0 0 1rem 0;
	}

	.modal-actions {
		display: flex;
		justify-content: flex-end;
		gap: 0.5rem;
	}

	.settings-body {
		flex: 1;
		min-height: 0;
		overflow-y: auto;
		overflow-x: hidden;
		/* The scroll box clips at its edges, and .field-error's outline and the
		   Models badge both stick out ~3px; this gutter makes room for them and
		   the negative margin keeps the contents where they were. */
		padding: 4px 0.25rem 4px 4px;
		margin: -4px 0 -4px -4px;
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
	}

	.settings-fields {
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
		border: none;
		padding: 0;
		margin: 0;
		min-width: 0;
	}

	.settings-fields:disabled {
		opacity: 0.55;
	}

	.settings-actions {
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
		flex-shrink: 0;
		padding-top: 0.75rem;
		margin-top: 0.5rem;
		border-top: 1px solid rgba(127, 127, 127, 0.2);
	}

	.action-row {
		display: flex;
		gap: 0.4rem;
		align-items: stretch;
	}

	.settings-actions button {
		flex: 1;
		font-weight: 600;
	}

	.settings-actions p {
		margin: 0;
		font-size: 0.85rem;
	}

	.field-error {
		outline: 1px solid #d33;
		outline-offset: 2px;
		border-radius: 6px;
	}

	.tree-toolbar {
		flex-shrink: 0;
		display: flex;
		justify-content: flex-start;
		padding: 0.4rem 0.6rem;
		border-top: 1px solid rgba(127, 127, 127, 0.2);
	}

	.tree-toolbar button {
		display: inline-flex;
		align-items: center;
		gap: 0.35rem;
		font-size: 0.75rem;
		padding: 0.25rem 0.5rem;
	}

	.icon-btn {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		padding: 0.4rem;
		line-height: 0;
	}

	.qmark {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 1.1em;
		height: 1.1em;
		border-radius: 50%;
		border: 1px solid rgba(127, 127, 127, 0.6);
		font-size: 0.7em;
		line-height: 1;
		opacity: 0.75;
		cursor: help;
		vertical-align: middle;
	}

	.tooltip-popup {
		position: fixed;
		transform: translateY(-100%);
		width: max-content;
		white-space: pre-line;
		background: #2a2a2a;
		color: #fff;
		font-size: 0.75rem;
		line-height: 1.35;
		padding: 0.4rem 0.6rem;
		border-radius: 4px;
		box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
		pointer-events: none;
		z-index: 1000;
	}

	.lock-icon {
		display: inline-flex;
		align-items: center;
		opacity: 0.7;
		vertical-align: middle;
	}

	.label-text {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
	}

	legend.locked {
		color: rgba(127, 127, 127, 0.9);
	}

	label.checkbox.locked,
	.advanced label.locked {
		color: rgba(127, 127, 127, 0.9);
	}

	.found-hint {
		font-size: 0.75rem;
		opacity: 0.6;
	}

	.resize-handle {
		cursor: col-resize;
		touch-action: none;
	}

	.resize-handle::after {
		content: '';
		display: block;
		width: 2px;
		height: 100%;
		margin: 0 auto;
		background: rgba(127, 127, 127, 0.3);
	}

	.path-row {
		display: flex;
		gap: 0.4rem;
		min-width: 0;
	}

	.toggle-all {
		flex-shrink: 0;
		padding: 0.15rem 0.5rem;
		font-size: 0.75rem;
	}

	.settings label {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		font-size: 0.85rem;
		opacity: 0.85;
	}

	.settings label.checkbox {
		flex-direction: row;
		align-items: center;
		gap: 0.4rem;
	}

	.advanced {
		border: 1px solid rgba(127, 127, 127, 0.3);
		border-radius: 6px;
		padding: 0.5rem 0.75rem;
	}

	.advanced summary {
		cursor: pointer;
		font-weight: 600;
	}

	.advanced label {
		margin-top: 0.6rem;
	}

	fieldset {
		border: 1px solid rgba(127, 127, 127, 0.3);
		border-radius: 6px;
		margin-top: 0.6rem;
	}

	legend {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 0.5rem;
		width: 100%;
	}

	.legend-text {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}

	.classes {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 0.2rem 0.5rem;
		max-height: 160px;
		overflow-y: auto;
	}

	input,
	button,
	select {
		font: inherit;
		padding: 0.4rem 0.6rem;
		border-radius: 6px;
		border: 1px solid rgba(127, 127, 127, 0.4);
		box-sizing: border-box;
	}

	input[type='number'] {
		width: 100%;
	}

	button {
		cursor: pointer;
	}

	button.danger {
		border-color: #d33;
		color: #d33;
	}

	.error {
		color: #d33;
	}

	.models-btn {
		position: relative;
		margin-left: auto;
		padding: 0.05rem 0.45rem;
		font-size: 0.75rem;
	}

	.models-badge {
		position: absolute;
		top: -3px;
		right: -3px;
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background: #2f7de1;
	}

	.model-description {
		display: block;
		margin-top: 0.3rem;
		font-size: 0.8rem;
		opacity: 0.7;
		line-height: 1.3;
	}

	.model-row {
		display: flex;
		gap: 0.4rem;
		align-items: center;
	}

	.model-row select {
		flex: 1;
		min-width: 0;
	}

	.settings-actions .history-btn,
	.settings-actions .queue-btn {
		flex: 0 0 auto;
		font-size: 0.8rem;
		font-weight: 400;
	}

	.hint {
		opacity: 0.6;
		font-size: 0.85rem;
	}

	.hint.warn {
		opacity: 0.9;
		color: #c98a2b;
		margin: -0.25rem 0 0.25rem;
	}

	.hint.checking {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}

	.spinner {
		width: 0.8em;
		height: 0.8em;
		border: 2px solid currentColor;
		border-top-color: transparent;
		border-radius: 50%;
		animation: spin 0.7s linear infinite;
		flex: none;
	}

	@keyframes spin {
		to {
			transform: rotate(360deg);
		}
	}

	/* A disabled control still has to read as a control, not as absent. */
	input:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}

	.checkbox-setting {
		flex-direction: row;
		align-items: center;
		gap: 0.4rem;
	}

	.checkbox-setting input {
		width: auto;
	}

	.run {
		display: flex;
		flex-direction: column;
		gap: 1rem;
		min-width: 0;
		overflow: hidden;
	}

	.no-audio {
		color: #c98a2b;
	}

	.header {
		display: flex;
		align-items: baseline;
		gap: 0.75rem;
	}

	/* Reveals "..." one dot at a time by widening a clipped box, so it animates
	   without JS and without a timer in the store. steps(4, jump-none) walks
	   0 -> 1 across four frames: 0, 1, 2, 3 dots. */
	.ellipsis {
		display: inline-block;
		width: 1.5ch;
		overflow: hidden;
		vertical-align: bottom;
		white-space: pre;
		animation: ellipsis 1.6s steps(4, jump-none) infinite;
	}

	.ellipsis::after {
		content: '...';
	}

	@keyframes ellipsis {
		from {
			width: 0;
		}
		to {
			width: 1.5ch;
		}
	}

	@media (prefers-reduced-motion: reduce) {
		.ellipsis {
			animation: none;
			width: 1.5ch;
		}
	}

	.stats {
		display: grid;
		/* Fixed label column: "Previously analyzed:" is the longest label, so
		   rows keep their positions whether or not it is shown. */
		grid-template-columns: 11em minmax(0, 1fr);
		gap: 0.15rem 0.5rem;
		margin: -0.5rem 0 0;
		font-size: 0.85rem;
		opacity: 0.7;
		font-variant-numeric: tabular-nums;
	}

	.stats dd {
		margin: 0;
	}

	.summary {
		margin: -0.5rem 0 0;
		font-size: 0.85rem;
		opacity: 0.85;
		font-variant-numeric: tabular-nums;
	}

	.tree-panel {
		flex: 1;
		min-height: 0;
		display: flex;
		flex-direction: column;
		border: 1px solid rgba(127, 127, 127, 0.2);
		border-radius: 6px;
	}

	.tree {
		flex: 1;
		min-height: 0;
		overflow-y: auto;
		overflow-x: hidden;
	}

	.log-wrap {
		position: relative;
		flex-shrink: 0;
	}

	/* A row, not a column: this sits on the window's bottom edge, so anything
	   stacked under the version would be drawn off-screen. Reversed so the
	   version stays rightmost. */
	.version-box {
		position: absolute;
		top: 0;
		right: 0;
		display: flex;
		flex-direction: row-reverse;
		align-items: center;
		gap: 0.5rem;
		font-size: 0.75rem;
	}

	.version {
		opacity: 0.4;
		user-select: none;
	}

	.version.outdated {
		color: #d99a00;
		opacity: 1;
	}

	.update-link {
		color: #3b82f6;
		text-decoration: none;
	}

	.update-install {
		font-size: 0.75rem;
		padding: 0.1rem 0.5rem;
	}

	.update-error {
		color: #dc2626;
		max-width: 20rem;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	.log {
		font-size: 0.8rem;
	}

	.log pre {
		max-height: 200px;
		overflow: auto;
		background: rgba(127, 127, 127, 0.1);
		padding: 0.5rem;
		border-radius: 6px;
		white-space: pre-wrap;
		word-break: break-all;
	}
</style>
