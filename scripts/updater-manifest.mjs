// Rebuilds latest.json, the in-app updater's manifest, from the .sig files
// attached to a release, and uploads it over whatever copy is there.
//
//   node scripts/updater-manifest.mjs v2.3.0 [--dry-run]
//
// tauri-action writes latest.json too, but one matrix leg at a time, so the
// manifest only covers the legs that ran since it was last deleted. A release
// finished over several runs (`-f only=macos-arm` after a runner shortage) came
// out listing only the last leg. The .sig files accumulate across runs, so they
// are the complete record. Needs an authenticated `gh`.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const args = process.argv.slice(2);
const dryRun = args.includes('--dry-run');
const tag = args.find((a) => !a.startsWith('--'));
if (!tag) {
  console.error('usage: node scripts/updater-manifest.mjs <tag> [--dry-run]');
  process.exit(2);
}
const repo = process.env.GITHUB_REPOSITORY || 'OSU-Bee-Lab/buzzdetect';
const version = tag.replace(/^v/, '');

// Artifact -> the updater targets it serves. These are the names tauri-action
// uploads; the rename-assets job leaves the AppImage and installer in place
// under them. The .deb is renamed, so its url is dead, but the app never
// installs a .deb in place: the entry only announces the version.
const ARTIFACTS = {
  'buzzdetect_aarch64.app.tar.gz': ['darwin-aarch64', 'darwin-aarch64-app'],
  'buzzdetect_x64.app.tar.gz': ['darwin-x86_64', 'darwin-x86_64-app'],
  [`buzzdetect_${version}_x64-setup.exe`]: ['windows-x86_64', 'windows-x86_64-nsis'],
  [`buzzdetect_${version}_amd64.AppImage`]: ['linux-x86_64', 'linux-x86_64-appimage'],
  [`buzzdetect_${version}_amd64.deb`]: ['linux-x86_64-deb'],
};

const gh = (...a) => execFileSync('gh', a, { encoding: 'utf8' });

const assets = new Set(
  JSON.parse(gh('release', 'view', tag, '-R', repo, '--json', 'assets')).assets.map((a) => a.name)
);
const missing = Object.keys(ARTIFACTS).filter(
  (name) => !assets.has(`${name}.sig`) || (!name.endsWith('.deb') && !assets.has(name))
);
if (missing.length) {
  // Every release ships every platform, so a gap means a leg still has to be
  // built. Failing beats publishing a manifest that silently strands its users.
  console.error(`${tag} is missing these artifacts or their .sig:\n  ${missing.join('\n  ')}`);
  process.exit(1);
}

const dir = mkdtempSync(join(tmpdir(), 'updater-manifest-'));
gh('release', 'download', tag, '-R', repo, '-p', '*.sig', '-D', dir);

const platforms = {};
for (const [name, targets] of Object.entries(ARTIFACTS)) {
  const signature = readFileSync(join(dir, `${name}.sig`), 'utf8').trim();
  const url = `https://github.com/${repo}/releases/download/${tag}/${name}`;
  for (const target of targets) platforms[target] = { signature, url };
}

const file = join(dir, 'latest.json');
const manifest = { version, notes: '', pub_date: new Date().toISOString(), platforms };
writeFileSync(file, JSON.stringify(manifest, null, 2));
console.log(`latest.json for ${version}: ${Object.keys(platforms).join(', ')}`);
if (dryRun) console.log(`dry run, not uploaded: ${file}`);
else gh('release', 'upload', tag, file, '-R', repo, '--clobber');
