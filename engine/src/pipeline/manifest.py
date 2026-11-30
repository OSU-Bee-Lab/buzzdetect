import json
import os

# Lives in the output folder. Records the settings that determine the schema and
# resumability of the result files written there, so a later run can't silently
# append incompatible data (e.g. a different neuron set) to existing partials.
FNAME_MANIFEST = 'buzzdetect_manifest.json'

# fields that must match for a run to safely write into an existing output folder
KEYS_LOCKED = ('modelname', 'output_mode', 'classes_out', 'precision', 'framehop_prop',
               'full_quality_decode', 'gain')

# What a manifest written before a locked key existed implies for it. Resampling
# was soxr HQ until QQ became the default, so a manifest with no
# full_quality_decode came from a full-quality run. Gain didn't exist before it
# was recorded, so those runs were at unity.
KEYS_LEGACY = {'full_quality_decode': True, 'gain': 1.0}

# Locked once recorded, but with no legacy default: the number format the model
# ran in, 'fp32' or 'fp16' (a GPU worker given the model's reduced-precision
# graph). fp16 shifts activations by ~2e-2, so a folder must not hold both.
# Nothing recorded it before, and a folder written then may hold either --
# fp16 was already on by default on Apple silicon -- so an old manifest is
# taken at its word for nothing: it gains the key on its next run, and is
# locked from then on. Not to be confused with `precision`, which is the
# detection threshold.
KEYS_LOCKED_ONCE_RECORDED = ('inference_dtype',)

# Recorded for whoever reads the results, never compared: both follow from the
# model, which is locked already. `thresholds` is the model's suggested
# per-class threshold (config_model.json, written by buzzdetect-training), so a
# downstream tool can call detections without finding the model; absent when
# the model suggests none. A manifest written before these existed gets them
# added on the next run into its folder.
KEYS_INFO = ('framelength_s', 'thresholds')

# Also informational, but describing the most recent run rather than the model,
# so a later run into the folder overwrites them instead of back-filling. The
# app's run history is built from these.
KEYS_LATEST = ('dir_audio', 'dir_out')


def build_manifest(modelname, framehop_prop, precision, classes_out,
                   framelength_s=None, thresholds=None, dir_audio=None, dir_out=None,
                   full_quality_decode=False, gain=1.0, inference_dtype=None):
    output_mode = 'detections' if precision is not None else 'activations'
    info = {
        'framelength_s': framelength_s,
        'thresholds': thresholds,
        'dir_audio': os.path.abspath(dir_audio) if dir_audio else None,
        'dir_out': os.path.abspath(dir_out) if dir_out else None,
        # None when the caller can't know it yet (buzzdetect_cli's pre-run
        # reconcile); the analysis itself always records it.
        'inference_dtype': inference_dtype,
    }
    return {
        'modelname': modelname,
        'output_mode': output_mode,
        # only meaningful for activations; sorted so order of selection doesn't matter
        'classes_out': sorted(classes_out) if output_mode == 'activations' else None,
        'precision': precision,
        'framehop_prop': framehop_prop,
        'full_quality_decode': bool(full_quality_decode),
        'gain': float(gain),
        **{k: v for k, v in info.items() if v is not None},
    }


def read_manifest(dir_out):
    path = os.path.join(dir_out, FNAME_MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)


def write_manifest(dir_out, manifest):
    os.makedirs(dir_out, exist_ok=True)
    path = os.path.join(dir_out, FNAME_MANIFEST)
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2)


def diff_manifests(existing, current):
    """Return a list of human-readable conflicts between two manifests."""
    conflicts = []
    for key in KEYS_LOCKED:
        old = existing.get(key, KEYS_LEGACY.get(key))
        new = current.get(key)
        # classes_out is order-insensitive
        if key == 'classes_out' and old is not None and new is not None:
            if set(old) != set(new):
                added = sorted(set(new) - set(old))
                removed = sorted(set(old) - set(new))
                parts = []
                if added:
                    parts.append(f"added {', '.join(added)}")
                if removed:
                    parts.append(f"removed {', '.join(removed)}")
                conflicts.append(f"output classes differ ({'; '.join(parts)})")
        elif old != new:
            conflicts.append(f"{key}: existing={old!r}, requested={new!r}")
    for key in KEYS_LOCKED_ONCE_RECORDED:
        old, new = existing.get(key), current.get(key)
        if old is not None and new is not None and old != new:
            conflicts.append(f"{key}: existing={old!r}, requested={new!r}")
    return conflicts


def check_or_write_manifest(dir_out, manifest):
    """
    Reconcile a run's settings with any manifest already in the output folder.

    Returns (ok, message). If no manifest exists, writes one and returns ok=True.
    If one exists and matches, returns ok=True. If it conflicts, returns ok=False
    with a message explaining the mismatch; nothing is written.
    """
    existing = read_manifest(dir_out)
    if existing is None:
        write_manifest(dir_out, manifest)
        return True, None

    conflicts = diff_manifests(existing, manifest)
    if not conflicts:
        update = {k: manifest[k] for k in KEYS_INFO + KEYS_LOCKED_ONCE_RECORDED
                  if k in manifest and k not in existing}
        update.update({k: manifest[k] for k in KEYS_LATEST
                       if k in manifest and existing.get(k) != manifest[k]})
        if update:
            write_manifest(dir_out, {**existing, **update})
    if conflicts:
        msg = (
            f"Results have already been written to '{dir_out}' using different settings, so new "
            f"results would be incompatible with the existing files:\n  - "
            + "\n  - ".join(conflicts)
            + "\nEither match the existing settings, or choose an empty output folder."
        )
        return False, msg

    return True, None
