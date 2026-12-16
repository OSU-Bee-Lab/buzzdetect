"""Reads .mp3 files at full libsndfile speed without libsndfile's truncation.

See README.md in this directory for the full account: why libsndfile loses the
tail of a long mp3, which files are affected, the benchmarks, the alternatives
that were tried and rejected, and what the helper process is still for.

The body of a file is read through an ordinary `soundfile.SoundFile`, at full C
speed; only the tail libsndfile refuses to reach is decoded through a shim, and
that shim covers a couple of megabytes rather than the whole file.
"""

import atexit
import multiprocessing
import os
import sys
import threading

import numpy as np
import soundfile as sf

from multiprocessing import shared_memory

# libmpg123 issues two reads per MPEG frame during the scan, so this buffer is
# what keeps that from becoming two syscalls per frame. Measured: 1MB buffered
# virtual IO reads slightly *faster* than letting libsndfile open the path
# itself, so the shim costs nothing on the read path.
_BUFFER_BYTES = 1 << 20

# What libsndfile reports when it has no idea how long a file is. If a scan
# somehow fails we must not present this as a real frame count.
_SF_COUNT_MAX = 0x7FFFFFFFFFFFFFFF

# Where the work runs: 'auto' (a helper process only for a file that needs the
# whole-file scan, and only when another file is already open -- i.e. when there
# is contention to lose), 'always', or 'never'.
ENV_HELPERS = 'BUZZDETECT_MP3_HELPERS'

# Set to 'never' to read every file the way the driver did before it learned to
# read the body plainly: mpg123's whole-file length scan, and every read through
# the shim. Correct, and much slower. It exists so the two paths can be compared
# on the same corpus in the same session, and as somewhere to retreat to if a
# file ever turns out to defeat the layout arithmetic in a way its own
# validation does not catch.
ENV_TAILSCAN = 'BUZZDETECT_MP3_TAILSCAN'


# Where a long file is decoded in pieces (see `_Pieces`): 'auto' (on Windows,
# for a file too long for libsndfile's 32-bit positions there), 'always' (any
# CBR file, any platform: how the test suite exercises it off Windows), or
# 'never'.
ENV_PIECES = 'BUZZDETECT_MP3_PIECES'

# Samples per piece. Rounded down to whole MPEG frames. Small values exist for
# the tests, which run the piecewise reader over short fixtures.
ENV_PIECE_SAMPLES = 'BUZZDETECT_MP3_PIECE_SAMPLES'


# Tells LocalDriver to work the layout out for itself, as distinct from being
# handed None, which means there isn't one.
_DISCOVER = object()


def _tailscan_allowed():
    mode = os.environ.get(ENV_TAILSCAN, 'auto').strip().lower()
    return mode not in ('0', 'off', 'no', 'false', 'never')


# A helper is leased for the lifetime of one open file and returned to the
# pool, so this only ever binds if something opens more files concurrently
# than there are streamers. Past it, opens fall back in-process.
MAX_HELPERS = 32

# Longest a helper may take to answer before we give up on it and reopen the
# file in-process. Generous on purpose: the first read of a file includes the
# whole mpg123 scan, which is minutes on a slow network mount.
REPLY_TIMEOUT_S = 600


def _id3v2_size(fileobj):
    """Byte length of a leading ID3v2 tag, or 0 if there isn't one."""
    fileobj.seek(0)
    header = fileobj.read(10)
    if len(header) < 10 or header[:3] != b'ID3':
        return 0
    # 28-bit synchsafe integer: 7 bits per byte, high bit always clear.
    size = 0
    for byte in header[6:10]:
        size = (size << 7) | (byte & 0x7F)
    footer = 10 if header[5] & 0x10 else 0
    return 10 + size + footer


def _trailing_tag_size(path):
    """Byte length of an ID3v1 or APE trailer, or 0 if there isn't one.

    A trailer is not audio, so it must come off the byte count before the frame
    arithmetic below divides by a frame size.
    """
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        if size >= 128:
            f.seek(size - 128)
            if f.read(3) == b'TAG':
                return 128
        if size >= 32:
            f.seek(size - 32)
            if f.read(8) == b'APETAGEX':
                return 32
    return 0


# MPEG audio frame headers
#
# The tail is read through a shim that starts partway into the file, and
# libsndfile will only open such a thing if it begins on a real frame header --
# the same requirement the ID3 skip already exists to satisfy. So the driver has
# to be able to find one and be sure of it.

_BITRATES_V1_L3 = (None, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224,
                   256, 320, None)
_BITRATES_V2_L3 = (None, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144,
                   160, None)
_SAMPLERATES = {
    3: (44100, 48000, 32000),   # MPEG 1
    2: (22050, 24000, 16000),   # MPEG 2
    0: (11025, 12000, 8000),    # MPEG 2.5
}

# How many consecutive well-formed frames a candidate boundary must start.
# Audio data contains 0xFF bytes constantly; one plausible header proves
# nothing, but a header whose computed size lands exactly on the next header,
# three times over, is not a coincidence.
_CHAIN = 4


def _parse_header(buf, offset):
    """Decode the MPEG audio frame header at `offset`, or None if it isn't one.

    Layer III only. The other layers exist but no recorder in this project's
    corpora emits them, and accepting them would widen what counts as a valid
    boundary for no gain.
    """
    if offset + 4 > len(buf):
        return None
    b0, b1, b2, b3 = buf[offset], buf[offset + 1], buf[offset + 2], buf[offset + 3]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return None

    version = (b1 >> 3) & 0x03      # 3=MPEG1, 2=MPEG2, 0=MPEG2.5, 1=reserved
    layer = (b1 >> 1) & 0x03        # 1 == Layer III
    if version == 1 or layer != 1:
        return None

    bitrate_index = (b2 >> 4) & 0x0F
    samplerate_index = (b2 >> 2) & 0x03
    if samplerate_index == 3:
        return None
    table = _BITRATES_V1_L3 if version == 3 else _BITRATES_V2_L3
    bitrate = table[bitrate_index]
    if bitrate is None:             # 0 is "free format", 15 is reserved
        return None

    samplerate = _SAMPLERATES[version][samplerate_index]
    padding = (b2 >> 1) & 0x01
    channels = 1 if ((b3 >> 6) & 0x03) == 3 else 2
    samples = 1152 if version == 3 else 576
    size = (samples // 8) * bitrate * 1000 // samplerate + padding

    return {
        'offset': offset,
        'version': version,
        'bitrate': bitrate,
        'samplerate': samplerate,
        'channels': channels,
        'samples': samples,
        'size': size,
    }


def _chain_ok(buf, header, chain=_CHAIN):
    """Do `chain` consecutive consistent frames start here?"""
    at = header
    for _ in range(chain - 1):
        following = _parse_header(buf, at['offset'] + at['size'])
        if following is None:
            return False
        for key in ('version', 'samplerate', 'channels', 'bitrate'):
            if following[key] != header[key]:
                return False
        at = following
    return True


def _find_frame(buf, start=0, chain=_CHAIN):
    """Header of the first validated frame at or after `start` in `buf`.

    `buf` must have room for the whole chain past the boundary being looked
    for, or a real boundary near its end will be rejected. The file's last
    frames have no room for a chain, so they are checked a different way --
    see `_last_frame_offset`.
    """
    at = start
    limit = len(buf) - 4
    while at <= limit:
        index = buf.find(b'\xff', at)
        if index < 0 or index > limit:
            return None
        header = _parse_header(buf, index)
        if header is not None and _chain_ok(buf, header, chain):
            return header
        at = index + 1
    return None


# Enough bytes to hold _CHAIN frames of any bitrate this driver accepts, so a
# boundary search never fails for want of room to validate.
_SEARCH_BYTES = 1 << 13


class _Layout:
    """Where a constant-bitrate mp3's frames are, worked out by arithmetic.

    libsndfile gets an mp3's length wrong because it assumes every frame is as
    long as the first, and on these recorders the first is a padded one. But a
    CBR stream's frames average exactly 144 * bitrate / samplerate bytes -- the
    padding bit is how an integer frame size tracks that non-integer average --
    so the audio byte count divided by it gives the frame count exactly, and the
    same arithmetic gives the byte offset of any frame to within a byte or two.

    That collapses the whole mpg123 length scan into a division, and it is what
    lets the driver find the one frame boundary it needs near the end of the
    file without reading the rest of it.

    Built by `read_layout`, which validates it and returns None if the file is
    not the shape this assumes.
    """

    def __init__(self, path, audio_start, header, bytes_per_frame, n_frames):
        self.audio_start = audio_start
        self.samplerate = header['samplerate']
        self.channels = header['channels']
        self.samples_per_frame = header['samples']
        self.bytes_per_frame = bytes_per_frame
        self.n_frames = n_frames
        self.frames = n_frames * header['samples']
        # What libsndfile will say the file's length is: it extrapolates from
        # the first frame and counts the whole file, tag included. Predicting it
        # is how the driver confirms libsndfile is doing what it assumes -- see
        # LocalDriver._agrees.
        self.estimate = os.path.getsize(path) * header['samples'] // header['size']

    def _search_window(self, index):
        guess = self.audio_start + int(index * self.bytes_per_frame)
        # Frames are at least 104 bytes at the bitrates accepted here, so a
        # window of a third of a frame either side can only contain the one
        # boundary being looked for.
        margin = max(8, int(self.bytes_per_frame) // 3)
        return guess, margin, max(self.audio_start, guess - margin)

    def last_frame_ok(self, path, audio_end):
        """Does the predicted last frame exist, and end where the audio does?

        The end of the file is where a wrong frame count shows up, and it is
        also the one place a chain of following frames cannot be required --
        there are none. So the check is the other way round: a header where the
        arithmetic says the last frame starts, whose own length lands on the
        end of the audio.
        """
        guess, margin, window = self._search_window(self.n_frames - 1)
        with open(path, 'rb') as f:
            f.seek(window)
            buf = f.read(margin * 2 + 8)
        at = 0
        while True:
            index = buf.find(b'\xff', at)
            if index < 0:
                return False
            header = _parse_header(buf, index)
            if header is not None and abs(window + index - guess) <= margin:
                if abs(window + index + header['size'] - audio_end) <= 2:
                    return True
            at = index + 1

    def frame_offset(self, path, index):
        """Byte offset of frame `index`, verified against a real header.

        The arithmetic lands within a byte or two; the search around it is what
        makes the answer exact, and the validation is what makes a wrong guess
        fail loudly instead of handing libsndfile the middle of a frame.
        """
        guess, margin, window = self._search_window(index)
        with open(path, 'rb') as f:
            f.seek(window)
            buf = f.read(margin * 2 + _SEARCH_BYTES)
        header = _find_frame(buf)
        if header is None:
            return None
        offset = window + header['offset']
        if abs(offset - guess) > margin:
            return None
        return offset


def read_layout(path):
    """The CBR layout of `path`, or None if it does not have one.

    Cheap -- a handful of small reads, no decoding -- which is what lets `Driver`
    ask, before it opens anything, whether this file is going to need the scan.

    Everything the fast read path assumes is checked here, so a file that is
    VBR, free-format, oddly framed, or simply not what it looks like drops back
    to the scan rather than being read wrongly.
    """
    if not _tailscan_allowed():
        return None
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        skip = _id3v2_size(f)
        f.seek(skip)
        buf = f.read(_SEARCH_BYTES)
    header = _find_frame(buf)
    if header is None:
        return None
    audio_start = skip + header['offset']

    audio_bytes = size - audio_start - _trailing_tag_size(path)
    if audio_bytes <= 0:
        return None

    # 144 = 1152 samples / 8 bits per byte. MPEG 2 and 2.5 carry half as many
    # samples per frame, and so half as many bytes.
    bytes_per_frame = 144.0 * header['bitrate'] * 1000 / header['samplerate']
    if header['version'] != 3:
        bytes_per_frame /= 2
    n_frames = int(round(audio_bytes / bytes_per_frame))
    if n_frames < 2:
        return None

    layout = _Layout(path, audio_start, header, bytes_per_frame, n_frames)

    # Validate. A VBR file's frames drift away from the average immediately, so
    # probing offsets across the file is what rules it out; the last frame is
    # probed separately because that is the one the tail read depends on and
    # the one an appended non-audio trailer would break.
    for fraction in (0.05, 0.25, 0.5, 0.75, 0.95):
        index = int((n_frames - 1) * fraction)
        if layout.frame_offset(path, index) is None:
            return None
    if not layout.last_frame_ok(path, audio_start + audio_bytes):
        return None
    return layout


class _LengthHidingFile:
    """File-like shim that exposes path[skip:] but refuses to state its length.

    Reporting 0 for the length is what forces libsndfile down its
    mpg123_scan() path. The tag has to be skipped as well: with no length to
    work from, libsndfile cannot navigate a leading ID3v2 tag and rejects the
    file outright as "Format not recognised", so the shim presents the first
    MPEG frame at virtual offset 0.

    `skip` names the byte to present as offset 0. Left unset it is the end of
    the ID3v2 tag, which is the whole-file case; the tail read passes the offset
    of a frame boundary near the end instead, so the scan libsndfile is being
    pushed into covers a couple of megabytes rather than gigabytes.
    """

    def __init__(self, path, skip=None):
        self._file = open(path, 'rb', buffering=_BUFFER_BYTES)
        self._skip = _id3v2_size(self._file) if skip is None else skip
        self._length = max(0, os.path.getsize(path) - self._skip)
        # Only a seek to the very end may answer with the lie -- libsndfile
        # calls tell() constantly for ordinary bookkeeping and mis-answering
        # those corrupts its parsing.
        self._at_end = False
        self._file.seek(self._skip)

    def read(self, count=-1):
        return self._file.read(count)

    def readinto(self, buffer):
        # Present so python-soundfile's vio_read uses the zero-copy path;
        # measured at roughly half the open-time cost of falling back to
        # read(), which matters across the scan's millions of calls.
        return self._file.readinto(buffer)

    def tell(self):
        position = self._file.tell() - self._skip
        if self._at_end and position == self._length:
            return 0
        return position

    def seek(self, offset, whence=os.SEEK_SET):
        self._at_end = (whence == os.SEEK_END and offset == 0)
        if whence == os.SEEK_END:
            position = self._file.seek(self._skip + self._length + offset, os.SEEK_SET)
            return 0 if self._at_end else position - self._skip
        if whence == os.SEEK_SET:
            return self._file.seek(offset + self._skip, os.SEEK_SET) - self._skip
        return self._file.seek(offset, whence) - self._skip

    def close(self):
        self._file.close()


# How the tail read is stitched onto the body
#
# Only the last fraction of a percent of a file is past libsndfile's clamp, so
# the body is read through an ordinary SoundFile at full C speed and only the
# tail comes from a shim. The seam is the delicate part.
#
# An mp3 decode that starts partway into a file is wrong for its first frame or
# two -- the bit reservoir lets a frame borrow space from its predecessors --
# and then converges. Measured on the Solar Eclipse corpus: two frames, always.
# What is not always true is that it converges *exactly*. Of two adjacent frame
# boundaries, one reproduces the continuous decode bit for bit and the other
# leaves a residual of ~2.4e-7 that never dies away, because mpg123's synthesis
# state ends up aligned differently and sums the same window in a different
# order. Which of the two is the right one is not predictable from the file --
# it was measured to alternate with the start frame, with a phase that varies
# between regions of the same file.
#
# So the driver does not predict it, it checks it: it decodes the overlap it
# has just read from the body a second time through the fragment, and keeps the
# boundary whose overlap comes back identical. That costs one extra decode of a
# few thousand samples, and it turns a coin flip into a guarantee.
#
# benchmarks/mp3-driver-gpu/STEP1_RESULT.md has the measurements.

# How far before the clamp the tail fragment begins. Large enough that the
# decoder's warm-up and the verification window both fit before the seam,
# small enough that the scan it forces stays trivial.
_OVERLAP_FRAMES = 12

# Frames of already-decoded body re-decoded through the fragment to choose the
# boundary. Convergence out of a mid-stream start was measured at two frames, so
# this is the warm-up twice over, and a mismatched boundary perturbs roughly 40%
# of samples -- enormously more evidence than the decision needs.
_VERIFY_FRAMES = 4

# Largest sample-wise difference from the body's decode that a seam boundary may
# leave and still be adopted. Where mpg123's synthesis reproduces the body
# exactly one boundary has residual 0 and is taken outright; where it does not
# (arm64/NEON) the residual is ~3e-8 on either boundary, the last float32 digit,
# and the better of the two is used rather than re-reading the file. The
# boundary that is *wrong* leaves ~2e-7 on x86, which this also admits -- the
# same bound tests/test_mp3_driver.py holds the tail to.
_SEAM_TOLERANCE = 1e-6

# The smallest window worth deciding on. A mismatched boundary perturbs roughly
# 40% of samples, so even this many of them is overwhelming evidence.
_VERIFY_MINIMUM = 64

# How much audio the driver will re-decode to build a window when the caller's
# own read did not produce one. Past this it is cheaper to say the seam went
# unchecked than to pay for checking it.
_REPLAY_LIMIT = 1 << 21


class _FrameAligned:
    """A SoundFile whose every read, as libsndfile sees it, ends on a frame.

    libsndfile 1.2.2 loses audio when a read is resumed partway through an MPEG
    frame. On some stretches of real recordings (measured on the 47 h
    windows-troubleshoot file, on its seekable read paths: a plain SoundFile, a
    scanned shim, a piece) the read after a break mid-frame comes back as
    near-silence (~1e-9) for hundreds of samples instead of the audio an
    unbroken read returns; differences up to 0.67 after 1000-sample reads, and
    up to 0.03 at the streamer's own chunk boundaries, which are mid-frame
    because of its look-ahead. Reads that end on a frame boundary come back
    identical to an unbroken read, after any seek -- so that is all this does:
    it reads up to the last frame boundary the caller asked for, decodes the
    one frame past it, and keeps the rest of that frame for the next read.

    The cost is one extra libsndfile read of at most a frame per call; the
    caller's samples are still decoded straight into its buffer.

    `position` is where the track is now, in its own samples, and the track's
    sample 0 must be a frame boundary.
    """

    def __init__(self, track, per_frame, position=0):
        self._track = track
        self._per_frame = per_frame
        self._position = position   # where libsndfile is
        self._carry = None          # decoded past the caller's last read
        self.frames = track.frames
        self.samplerate = track.samplerate
        self.channels = track.channels

    def _drop_carry(self):
        """Forget the carry, putting libsndfile back where the caller is."""
        if self._carry is not None and self._carry.shape[0]:
            self.seek(self._position - self._carry.shape[0])
        self._carry = None

    def read(self, n_samples, dtype='float32', out=None):
        n = max(0, int(n_samples))
        carry = self._carry
        if carry is not None and carry.dtype != np.dtype(dtype):
            self._drop_carry()
            carry = None
        if out is None:
            shape = (n,) if self.channels == 1 else (n, self.channels)
            out = np.empty(shape, dtype=dtype)
        else:
            out = out[:n]

        filled = 0
        if carry is not None and carry.shape[0]:
            filled = min(n, carry.shape[0])
            out[:filled] = carry[:filled]
            self._carry = carry[filled:] if filled < carry.shape[0] else None
        if filled == n:
            return out[:filled]

        per_frame = self._per_frame
        cut = ((self._position + n - filled) // per_frame) * per_frame
        if cut > self._position:
            ask = cut - self._position
            got = self._track.read(ask, dtype=dtype, out=out[filled:filled + ask])
            filled += got.shape[0]
            self._position += got.shape[0]
            if got.shape[0] < ask:
                return out[:filled]     # the end of the stream

        if filled < n:
            block = per_frame - self._position % per_frame
            spare = self._track.read(block, dtype=dtype)
            self._position += spare.shape[0]
            take = min(n - filled, spare.shape[0])
            out[filled:filled + take] = spare[:take]
            filled += take
            if take < spare.shape[0]:
                self._carry = spare[take:]
        return out[:filled]

    def seek(self, sample_index):
        self._carry = None
        self._position = self._track.seek(sample_index)
        return self._position

    def tell(self):
        carried = 0 if self._carry is None else self._carry.shape[0]
        return self._position - carried

    def seekable(self):
        return True

    def close(self):
        self._carry = None
        self._track.close()


def _probe_window(track, first, boundary, window, per_frame):
    """Decode the `window` samples of `track` just before absolute `boundary`.

    `track` has decoded nothing yet and its sample 0 is absolute sample
    `first`, a frame boundary. Returns the window and whatever came out with it
    past `boundary`: every read here covers whole frames, so the overshoot is
    already the start of what follows and is handed out next, and the track is
    never asked to resume partway through a frame.
    """
    start = boundary - window
    aligned = ((start - first) // per_frame) * per_frame
    _skip_frames(track, aligned, per_frame)

    lead = (start - first) - aligned
    need = lead + window
    whole = -(-need // per_frame) * per_frame
    got = track.read(whole, dtype='float32')
    if got.shape[0] < need:
        raise EOFError('the fragment ended before the seam')
    return got[lead:lead + window], got[lead + window:]


def _skip_frames(track, count, per_frame):
    """Decode and throw away `count` samples, a whole number of frames.

    See LocalDriver._skip_aligned for why this is a whole-frame read and not a
    seek.
    """
    if count % per_frame:
        raise ValueError('fragment reads must cover whole frames')
    step = per_frame * 910          # ~1M samples, still whole frames
    while count > 0:
        got = track.read(min(step, count), dtype='float32')
        if got.shape[0] == 0:
            raise EOFError('the fragment ended before the seam')
        count -= got.shape[0]


# Decoding a long file in pieces
#
# libsndfile 1.2.2 asks mpg123 for an mp3's length, and seeks in it, through
# mpg123's off_t functions. On Windows off_t is 32 bits, so a file of 2^31
# samples or more (13.5 h at 44.1 kHz) cannot be measured or seeked there:
# libsndfile scans the whole file, overflows, reports a length of 2^63 - 1 and
# marks the file unseekable. Every positional call the driver makes is broken
# for such a file, and the field recordings are 47-50 h each.
#
# So on Windows a long CBR file is never opened whole. It is presented to
# libsndfile as a series of byte ranges ("pieces") of about 2^30 samples, each
# starting on a frame boundary, and inside a piece every position fits in 32
# bits. A piece's byte range is shown with its length, so libsndfile estimates
# rather than scans and opening one is instant; the length shown is padded so
# the estimate can never come out short and clamp the end of the piece away
# (the same truncation the tail read exists for). Pieces after the first begin
# _OVERLAP_FRAMES early, and the join is chosen exactly as the tail's seam is:
# re-decode a window the previous piece has just produced and keep the frame
# boundary that reproduces it.
#
# Measured on the 47 h windows-troubleshoot file on Windows: every reference
# window decoded on macOS, where nothing overflows, matches to within 1.7e-7,
# and the length is exact. README.md has the numbers.

# Windows' off_t, and so the longest stream libsndfile can measure there.
_OFF_T_LIMIT = 1 << 31

# Headroom under that limit, in samples, for both deciding which files need
# pieces and capping the piece size: libsndfile's estimate of a piece runs a
# frame or two (or, at low bitrates, a few percent) past its true length.
_OFF_T_HEADROOM = 1 << 26

_PIECE_SAMPLES = 1 << 30

# Frames past a piece's nominal end included in its byte range. Nothing past
# the end is read from a piece, but mpg123 is happier finding the next header
# where it expects one than finding the end of the stream.
_PIECE_END_MARGIN = 4


def _pieces_wanted(layout):
    """Does this file have to be decoded in pieces on this machine?"""
    mode = os.environ.get(ENV_PIECES, 'auto').strip().lower()
    if mode in ('0', 'off', 'no', 'false', 'never'):
        return False
    if mode in ('1', 'on', 'yes', 'true', 'always'):
        return True
    return os.name == 'nt' and _too_long(layout.frames, layout.estimate)


def _too_long(*lengths):
    """Would libsndfile overflow on Windows for a stream of any of `lengths`?"""
    return max(lengths) + _OFF_T_HEADROOM >= _OFF_T_LIMIT


def _piece_samples(layout):
    per_frame = layout.samples_per_frame
    raw = os.environ.get(ENV_PIECE_SAMPLES, '').strip()
    samples = int(raw) if raw else _PIECE_SAMPLES
    # Long enough that a join's overlap and verification window fit inside one
    # piece; short enough that no piece can overflow.
    shortest = (_OVERLAP_FRAMES + _VERIFY_FRAMES + 2) * per_frame
    longest = (_OFF_T_LIMIT - 2 * _OFF_T_HEADROOM) // 2 * 2
    samples = min(max(samples, shortest), longest)
    return (samples // per_frame) * per_frame


class _BoundedFile:
    """File-like shim over path[start:end] that reports a length of `reported`.

    Reads stop at `end`, whatever is reported. Reporting more than is really
    there is deliberate (see `_Pieces._open_piece`): libsndfile extrapolates the
    sample count from the reported length and the first frame's size, and
    clamps reads to that, so the report is padded to keep the estimate from ever
    falling short. Once the real bytes run out mpg123 simply sees the end of
    the stream.

    As with `_LengthHidingFile`, the lie is told only to the seek-to-end that
    asks for the length, not to the tell()s libsndfile uses for bookkeeping.
    """

    def __init__(self, path, start, end, reported):
        self._file = open(path, 'rb', buffering=_BUFFER_BYTES)
        self._start = start
        self._length = end - start
        self._reported = reported
        self._at_end = False
        self._file.seek(start)

    def _left(self):
        return max(0, self._length - (self._file.tell() - self._start))

    def read(self, count=-1):
        left = self._left()
        count = left if count is None or count < 0 else min(count, left)
        return self._file.read(count)

    def readinto(self, buffer):
        view = memoryview(buffer)
        left = self._left()
        if left < len(view):
            view = view[:left]
        return self._file.readinto(view)

    def tell(self):
        if self._at_end:
            return self._reported
        return self._file.tell() - self._start

    def seek(self, offset, whence=os.SEEK_SET):
        self._at_end = (whence == os.SEEK_END and offset == 0)
        if self._at_end:
            self._file.seek(self._start + self._length, os.SEEK_SET)
            return self._reported
        if whence == os.SEEK_END:
            target = self._start + self._length + offset
        elif whence == os.SEEK_SET:
            target = self._start + offset
        else:
            target = self._file.tell() + offset
        return self._file.seek(max(self._start, target), os.SEEK_SET) - self._start

    def close(self):
        self._file.close()


class PiecewiseError(OSError):
    """A long mp3 could not be decoded in pieces."""


class _Pieces:
    """soundfile.SoundFile-alike over a long CBR mp3, decoded in pieces.

    Presents the whole file -- `frames`, `samplerate`, `channels`, `read`,
    `seek` -- while libsndfile only ever sees one piece of fewer than 2^31
    samples at a time. LocalDriver uses it in place of the plain SoundFile it
    would otherwise read the body through.

    Reads are what one continuous decode produces, across joins included,
    because each join is verified against the decode it continues. A seek opens
    the piece holding the target and seeks inside it, which returns what a seek
    in the whole file returns: an mpg123 seek resets the decoder, so which frame
    the piece starts on stops mattering (the same measurement the tail's seek
    path rests on).
    """

    def __init__(self, path, layout, piece_samples):
        self._path = path
        self._layout = layout
        per_frame = layout.samples_per_frame
        self._per_frame = per_frame
        self._piece_frames = piece_samples // per_frame
        self._piece_samples = self._piece_frames * per_frame
        self._n_pieces = -(-layout.n_frames // self._piece_frames)
        self._audio_end = os.path.getsize(path) - _trailing_tag_size(path)

        self.samplerate = layout.samplerate
        self.channels = layout.channels
        self.frames = layout.frames

        self._index = None      # which piece is open
        self._shim = None
        self._track = None
        self._first = 0         # absolute sample of the open track's sample 0
        self._carry = None      # samples a join decoded but has not handed out
        self._position = 0
        self._fresh = True      # nothing decoded since the last seek

        self._adopt(0, *self._open_piece(0, 0), carry=None)

    # Pieces
    #
    def _piece_end(self, index):
        return min((index + 1) * self._piece_frames, self._layout.n_frames) * self._per_frame

    def _open_piece(self, index, overlap):
        """Open piece `index`, starting `overlap` frames before its first sample.

        Returns (shim, track, first_sample). Raises PiecewiseError if the frame
        arithmetic cannot find the boundary or libsndfile will not open it.
        """
        layout = self._layout
        first_frame = index * self._piece_frames - overlap
        if first_frame < 0:
            raise PiecewiseError(f'piece {index} cannot start {overlap} frames early')
        last_frame = (index + 1) * self._piece_frames + _PIECE_END_MARGIN

        if first_frame == 0:
            start = layout.audio_start
        else:
            start = layout.frame_offset(self._path, first_frame)
        if last_frame >= layout.n_frames:
            end = self._audio_end
            last_frame = layout.n_frames
        else:
            end = layout.frame_offset(self._path, last_frame)
        if start is None or end is None or end <= start:
            raise PiecewiseError(f'could not locate the frames of piece {index}')

        with open(self._path, 'rb') as f:
            f.seek(start)
            header = _parse_header(f.read(4), 0)
        if header is None:
            raise PiecewiseError(f'piece {index} does not start on a frame header')

        # Pad the length libsndfile is shown so its estimate (shown length times
        # samples per frame over the first frame's size) is at least one frame
        # more than the piece holds, whether the first frame is padded or not.
        n_frames = last_frame - first_frame
        reported = max(end - start, n_frames * header['size']) + header['size']
        estimate = reported * header['samples'] // header['size']
        if estimate >= _OFF_T_LIMIT:
            raise PiecewiseError(f'piece {index} is too long for libsndfile '
                                 f'({estimate:,} samples)')

        shim = _BoundedFile(self._path, start, end, reported)
        try:
            track = sf.SoundFile(shim)
        except Exception as e:
            shim.close()
            raise PiecewiseError(f'libsndfile would not open piece {index}: {e}') from e
        if track.samplerate != self.samplerate or track.channels != self.channels:
            track.close()
            shim.close()
            raise PiecewiseError(f'piece {index} decodes as a different stream')
        return shim, track, first_frame * self._per_frame

    def _adopt(self, index, shim, track, first, carry):
        """Make `track` the open piece. It has decoded nothing, or else whole
        frames up to `carry`, which begins at the piece's first sample."""
        self._release()
        position = 0 if carry is None else index * self._piece_samples - first + carry.shape[0]
        self._index = index
        self._shim = shim
        self._track = _FrameAligned(track, self._per_frame, position)
        self._first = first
        self._carry = carry

    def _release(self):
        if self._track is not None:
            self._track.close()
            self._track = None
        if self._shim is not None:
            self._shim.close()
            self._shim = None
        self._index = None
        self._carry = None

    def _open_for_seek(self, index):
        if self._index == index:
            return
        overlap = 0 if index == 0 else _OVERLAP_FRAMES
        self._adopt(index, *self._open_piece(index, overlap), carry=None)

    def _cross(self, reference):
        """Move from the open piece to the next, continuing the decode.

        `reference` is the end of what the open piece just produced in the
        caller's read. Of the two frame boundaries either side of the overlap,
        the one whose decode of that window comes back identical is kept; see
        LocalDriver._ensure_tail, which this mirrors.
        """
        index = self._index + 1
        boundary = index * self._piece_samples
        best = None         # (residual, shim, track, first, carry)
        for overlap in (_OVERLAP_FRAMES, _OVERLAP_FRAMES + 1):
            try:
                shim, track, first = self._open_piece(index, overlap)
            except PiecewiseError:
                continue
            try:
                if reference is None:
                    _, carry = _probe_window(track, first, boundary, 0, self._per_frame)
                    self._adopt(index, shim, track, first, carry)
                    _warn_once(
                        'piece-unverified',
                        f'joining the pieces of {os.path.basename(self._path)} without '
                        'a read to check the join against. Samples near the join may '
                        'differ from a whole-file decode in the last digit; nothing '
                        'is lost or repeated.'
                    )
                    return
                got, carry = _probe_window(track, first, boundary,
                                           reference.shape[0], self._per_frame)
                residual = float(np.max(np.abs(got - reference))) if got.size else 0.0
                if residual == 0.0:
                    if best is not None:
                        best[2].close()
                        best[1].close()
                    self._adopt(index, shim, track, first, carry)
                    return
                if residual <= _SEAM_TOLERANCE and (best is None or residual < best[0]):
                    if best is not None:
                        best[2].close()
                        best[1].close()
                    best = (residual, shim, track, first, carry)
                    continue
            except Exception:
                pass
            track.close()
            shim.close()

        if best is None:
            raise PiecewiseError(
                f'could not join pieces {index - 1} and {index} of '
                f'{os.path.basename(self._path)}: neither frame boundary '
                'reproduced the decode'
            )
        _, shim, track, first, carry = best
        self._adopt(index, shim, track, first, carry)

    # Reading
    #
    def _take(self, n_samples, dtype, out):
        """Up to `n_samples` from the open piece, out of the carry first."""
        carry = self._carry
        if carry is None or carry.shape[0] == 0:
            self._carry = None
            if out is None:
                return self._track.read(n_samples, dtype=dtype)
            return self._track.read(n_samples, dtype=dtype, out=out[:n_samples])

        take = min(n_samples, carry.shape[0])
        head, self._carry = carry[:take], carry[take:]
        if take < n_samples:
            rest = self._track.read(n_samples - take, dtype='float32')
            if rest.shape[0]:
                head = np.concatenate((head, rest))
        if dtype != 'float32':
            head = head.astype(dtype)
        if out is None:
            return head
        out[:head.shape[0]] = head
        return out[:head.shape[0]]

    def read(self, n_samples, dtype='float32', out=None):
        want = max(0, min(int(n_samples), self.frames - self._position))
        if want == 0:
            return self._empty(dtype, out)

        end = self._piece_end(self._index)
        if (self._fresh and self._index + 1 < self._n_pieces
                and end - self._position < _VERIFY_MINIMUM):
            # A read beginning a handful of samples before a join, straight
            # after a seek, leaves nothing to check the join against. It needs
            # nothing: seek the next piece to the same place and serve the read
            # from there, which is what a seek in the whole file returns.
            self._open_for_seek(self._index + 1)
            self._track.seek(self._position - self._first)
            end = self._piece_end(self._index)

        if self._position + want <= end:
            data = self._take(want, dtype, out)
            self._position += data.shape[0]
            self._fresh = False
            return data

        # The read crosses one join or more. Decode as float32 throughout, so
        # each join can be checked against what came before it.
        parts = []
        remaining = want
        while remaining > 0:
            end = self._piece_end(self._index)
            if self._position >= end:
                if self._index + 1 >= self._n_pieces:
                    break
                last = parts[-1] if parts else None
                window = _VERIFY_FRAMES * self._per_frame
                if last is not None and last.shape[0] >= _VERIFY_MINIMUM:
                    reference = last[-min(window, last.shape[0]):]
                else:
                    reference = None
                self._cross(reference)
                continue
            got = self._take(min(remaining, end - self._position), 'float32', None)
            if got.shape[0] == 0:
                break
            parts.append(got)
            self._position += got.shape[0]
            remaining -= got.shape[0]
            self._fresh = False

        data = np.concatenate(parts) if len(parts) > 1 else (
            parts[0] if parts else self._empty('float32', None))
        if dtype != 'float32':
            data = data.astype(dtype)
        if out is None:
            return data
        out[:data.shape[0]] = data
        return out[:data.shape[0]]

    def _empty(self, dtype, out):
        if out is not None:
            return out[:0]
        shape = (0,) if self.channels == 1 else (0, self.channels)
        return np.zeros(shape, dtype=dtype)

    def seek(self, sample_index):
        target = max(0, min(int(sample_index), self.frames))
        index = min(target // self._piece_samples, self._n_pieces - 1)
        self._open_for_seek(index)
        self._carry = None
        self._track.seek(target - self._first)
        self._position = target
        self._fresh = True
        return target

    def tell(self):
        return self._position

    def seekable(self):
        return True

    def close(self):
        self._release()


class LocalDriver:
    """soundfile.SoundFile-alike that reports and reads an mp3's true length.

    libsndfile extrapolates an mp3's length from the size of its first frame
    and then hard-clamps reads and seeks to that guess, which silently strands
    the tail of any file whose first frame is padded (measured: 301.7s lost off
    a 49.7h recording, and unreachable at the C API too, not just through
    python-soundfile). README.md tells that story in full.

    The file is opened plainly, and read plainly for as long as libsndfile is
    willing -- which is everything but the last 0.17%. The true length comes
    from arithmetic on the file's size rather than from a scan (`_Layout`), and
    the audio past the clamp is decoded through a shim that presents only the
    last couple of megabytes. So the whole-file scan and the whole-file Python
    read path that the first version of this driver paid for are both gone, and
    what replaces them is a division and one small decode at the seam.

    If any of that does not hold -- a VBR file, a stream that does not frame the
    way the arithmetic assumes, a seam that will not verify -- the driver falls
    back to `_open_scanned`, which is the original implementation: ordinary
    libsndfile opened through a shim that withholds the file's length, which
    forces mpg123's exact scan. Correct, slower, and rare.

    Reads are bit-identical to what the scanned driver produced, for the way the
    streamer reads -- seek to a chunk's start, one read of the chunk's length --
    and for any single read that crosses the seam, and for any read after a
    seek. That qualification is not hedging: libsndfile's own mp3 output depends
    on where the caller seeks and on where it breaks its reads, so "identical"
    only means anything against a stated access pattern -- the old driver is not
    one fixed answer either. The three corners where this driver deliberately
    answers differently, all of them by <=2.4e-7 and none of them reachable from
    the streamer, are listed in benchmarks/mp3-driver-gpu/STEP1_RESULT.md and
    asserted as bounds in tests/test_mp3_driver.py.

    The check that settles it in practice: the Solar Eclipse corpus analysed
    through both read paths produces byte-identical per-file CSVs.

    `Driver` is what the driver map hands out.
    """

    def __init__(self, path, layout=_DISCOVER):
        self.path_audio = path
        self._layout = None
        self._plain = None
        self._clamp = 0
        self._tail = None
        self._tail_shim = None
        self._tail_first = 0        # absolute sample index of the fragment's frame 0
        self._tail_overlap = None   # the boundary that verified, in frames before the seam
        self._tail_position = None  # absolute sample index the fragment will hand out next
        self._scanned = None
        self._shim = None
        self._position = 0
        self._carry = None          # fragment samples decoded but not yet handed out
        self._seek_target = 0       # where the body track was last positioned

        self._open(path, layout)

    # Opening
    #
    def _open(self, path, layout):
        if layout is _DISCOVER:
            layout = read_layout(path)
        if layout is not None and _pieces_wanted(layout):
            try:
                pieces = _Pieces(path, layout, _piece_samples(layout))
            except PiecewiseError as e:
                if os.name == 'nt' and _too_long(layout.frames, layout.estimate):
                    # Nothing else can read this file here: the whole-file
                    # paths below are exactly what overflows.
                    raise PiecewiseError(
                        f'cannot read {os.path.basename(path)}: it is too long for '
                        f'libsndfile on Windows to open whole, and decoding it in '
                        f'pieces failed ({e})'
                    ) from e
                pieces = None
            if pieces is not None:
                # The pieces stand in for the plain body, and they reach the end
                # of the file, so there is no clamp and no tail to stitch on.
                self._layout = layout
                self._plain = pieces
                self._clamp = layout.frames
                self.samplerate = layout.samplerate
                self.channels = layout.channels
                self.frames = layout.frames
                return
        if layout is not None:
            try:
                plain = sf.SoundFile(path)
            except Exception:
                plain = None
            if plain is not None and self._agrees(plain, layout):
                self._layout = layout
                self._plain = _FrameAligned(plain, layout.samples_per_frame)
                self._clamp = plain.frames
                self.samplerate = layout.samplerate
                self.channels = layout.channels
                self.frames = layout.frames
                return
            if plain is not None:
                plain.close()
        self._open_scanned(path)

    @staticmethod
    def _agrees(plain, layout):
        """Do libsndfile and the arithmetic describe the same file?

        They are meant to disagree about the length -- that disagreement is the
        whole point -- but not arbitrarily: libsndfile's answer is the first
        frame's size extrapolated over the file, and the layout can predict that
        exactly (measured to the sample on every corpus file and fixture). So
        this is not a tolerance, it is a check that libsndfile is behaving the
        way the driver believes it does. A libsndfile that stopped extrapolating
        would fail it and get the scan, which is correct, just slower.
        """
        if plain.samplerate != layout.samplerate or plain.channels != layout.channels:
            return False
        if plain.frames <= 0 or layout.frames <= 0:
            return False
        if plain.frames == layout.frames:
            return True     # a libsndfile that measured it properly
        return abs(plain.frames - layout.estimate) <= layout.samples_per_frame

    def _open_scanned(self, path):
        """The original driver: force mpg123's scan and read through the shim."""
        self._scanned = self._scan(path)
        if self._scanned is None:
            # Any file the scan can't measure is still better served by
            # libsndfile's estimate than by refusing to read it at all -- a
            # wrong length is handled downstream as a short read at EOF.
            self._close_shim()
            self._scanned = sf.SoundFile(path)
            if not 0 < self._scanned.frames < _SF_COUNT_MAX:
                # ...unless libsndfile has no estimate either. 2^63 - 1 is its
                # way of saying it does not know, and passing that on as a
                # length makes the streamer try to chunk ~10^12 chunks.
                frames = self._scanned.frames
                self._scanned.close()
                self._scanned = None
                why = ('the file is too long for libsndfile on Windows to measure, '
                       'and it is not a constant-bitrate mp3 that could be read '
                       'in pieces') if os.name == 'nt' else 'libsndfile cannot measure it'
                raise OSError(f'cannot read {os.path.basename(path)}: {why} '
                              f'(reported length {frames})')

        self.samplerate = self._scanned.samplerate
        self.channels = self._scanned.channels
        self.frames = self._scanned.frames

    def _scan(self, path):
        try:
            self._shim = _LengthHidingFile(path)
            track = sf.SoundFile(self._shim)
        except Exception:
            return None
        if track.frames <= 0 or track.frames >= _SF_COUNT_MAX:
            track.close()
            return None
        return track

    def _close_shim(self):
        if self._shim is not None:
            self._shim.close()
            self._shim = None

    def _fall_back(self, reason):
        """Abandon the fast path mid-file and carry on with the scan."""
        _warn_once(
            'tail-seam',
            f'could not stitch the tail of {os.path.basename(self.path_audio)} '
            f'onto its body ({reason}); re-reading it the slow way. The audio is '
            'the same; the analysis of this file will take longer.'
        )
        self._close_tail()
        if self._plain is not None:
            self._plain.close()
            self._plain = None
        self._layout = None
        self._open_scanned(self.path_audio)
        self._scanned.seek(min(self._position, self._scanned.frames))

    # The tail
    #
    def _close_tail(self):
        if self._tail is not None:
            self._tail.close()
            self._tail = None
        if self._tail_shim is not None:
            self._tail_shim.close()
            self._tail_shim = None
        self._tail_position = None
        self._carry = None

    def _seam_boundary(self):
        """The last frame boundary at or before libsndfile's clamp."""
        per_frame = self._layout.samples_per_frame
        return (self._clamp // per_frame) * per_frame

    def _open_fragment(self, overlap):
        """A SoundFile over the file from `overlap` frames before the seam.

        Returns (shim, track, first_sample) or None. The shim withholds its
        length exactly as the whole-file one does, so libsndfile scans it -- but
        what it scans is now a couple of megabytes.
        """
        layout = self._layout
        per_frame = layout.samples_per_frame
        first_frame = self._seam_boundary() // per_frame - overlap
        if first_frame < 0:
            return None
        offset = layout.frame_offset(self.path_audio, first_frame)
        if offset is None:
            return None
        try:
            shim = _LengthHidingFile(self.path_audio, skip=offset)
            track = sf.SoundFile(shim)
        except Exception:
            return None
        if track.channels != self.channels or track.samplerate != self.samplerate:
            track.close()
            shim.close()
            return None
        return shim, track, first_frame * per_frame

    def _reference(self, body):
        """The samples just before the clamp, as the body decoded them.

        `body` is what the caller's read has already produced when that read
        crossed the seam, which for any chunk the streamer asks for is far more
        than enough. It is the right window precisely because it came out of one
        uninterrupted read: that is the decode the fragment has to continue.

        Failing that -- a read that begins at or a hair before the clamp -- the
        range from the last seek is replayed on a scratch track in a single
        call, as long as that is not more decoding than it is worth.

        What does *not* work, and was tried: handing this the tail end of an
        earlier body read. Those samples are real, but they come from a read
        libsndfile resumed partway through a frame, so they are not what any
        single decode of that range produces, and verifying against them chose
        the wrong boundary on all eight corpus files.

        Returns None when neither is possible; the window is then unknowable and
        the caller says so.
        """
        window = _VERIFY_FRAMES * self._layout.samples_per_frame

        if body is not None:
            take = min(window, body.shape[0])
            if take >= _VERIFY_MINIMUM:
                return body[body.shape[0] - take:]

        available = self._clamp - self._seek_target
        if available < _VERIFY_MINIMUM or available > _REPLAY_LIMIT:
            return None
        try:
            with sf.SoundFile(self.path_audio) as scratch:
                scratch.seek(self._seek_target)
                replay = scratch.read(available, dtype='float32')
        except Exception:
            return None
        if replay.shape[0] < _VERIFY_MINIMUM:
            return None
        return replay[-min(window, replay.shape[0]):]

    def _probe(self, track, first, window):
        """Decode the `window` samples immediately before the clamp.

        Returns those samples and whatever came out with them past the clamp.
        The reads here cover whole frames, so what follows the window is already
        the start of the tail and becomes the fragment's carry -- which is the
        point: the fragment is never asked to resume partway through a frame.
        """
        per_frame = self._layout.samples_per_frame
        start = self._clamp - window
        aligned = ((start - first) // per_frame) * per_frame
        self._skip_aligned(track, aligned)

        lead = (start - first) - aligned
        need = lead + window
        whole = -(-need // per_frame) * per_frame
        got = track.read(whole, dtype='float32')
        if got.shape[0] < need:
            raise EOFError('the fragment ended before the seam')
        return got[lead:lead + window], got[lead + window:]

    def _ensure_tail_for_seek(self):
        """Open a fragment for seeking into, without choosing between boundaries.

        Measured: seeking to a position inside the fragment returns exactly what
        seeking to the same position in the whole file returns, from either
        boundary -- an mpg123 seek resets the decoder, so which frame the
        fragment happens to start on stops mattering.
        """
        if self._tail is not None:
            return True
        for overlap in (_OVERLAP_FRAMES, _OVERLAP_FRAMES + 1):
            opened = self._open_fragment(overlap)
            if opened is None:
                continue
            shim, track, first = opened
            self._tail_shim, self._tail_first = shim, first
            self._tail = _FrameAligned(track, self._layout.samples_per_frame)
            self._tail_overlap = overlap
            self._tail_position = None
            self._carry = None
            return True
        return False

    def _ensure_tail(self, body):
        """Open the tail fragment on the boundary that decodes as the body did.

        Of the two frame boundaries either side, one continues the body's decode
        bit for bit and the other leaves a residual of ~2e-7 that never dies
        away. Which one is not predictable from the file, so it is measured:
        both are decoded over a window the body has already produced, and the
        one that comes back identical is kept.
        """
        if self._tail is not None:
            return True

        reference = self._reference(body)
        best = None         # (residual, shim, track, first, overlap, carry)
        for overlap in (_OVERLAP_FRAMES, _OVERLAP_FRAMES + 1):
            opened = self._open_fragment(overlap)
            if opened is None:
                continue
            shim, track, first = opened
            try:
                if reference is None:
                    _, carry = self._probe(track, first, 0)
                    self._adopt_tail(shim, track, first, overlap, carry)
                    _warn_once(
                        'tail-unverified',
                        'reading the tail of '
                        f'{os.path.basename(self.path_audio)} without a body read '
                        'to check the seam against, because the analysis reached '
                        'it without decoding through it. Samples may differ from '
                        'a whole-file decode in the last digit; nothing is lost '
                        'or repeated.'
                    )
                    return True

                got, carry = self._probe(track, first, reference.shape[0])
                residual = float(np.max(np.abs(got - reference))) if got.size else 0.0
                if residual == 0.0:
                    if best is not None:
                        best[2].close()
                        best[1].close()
                    self._adopt_tail(shim, track, first, overlap, carry)
                    return True
                if residual <= _SEAM_TOLERANCE and (best is None or residual < best[0]):
                    if best is not None:
                        best[2].close()
                        best[1].close()
                    best = (residual, shim, track, first, overlap, carry)
                    continue
            except Exception:
                pass
            track.close()
            shim.close()

        if best is not None:
            _, shim, track, first, overlap, carry = best
            self._adopt_tail(shim, track, first, overlap, carry)
            return True
        return False

    def _adopt_tail(self, shim, track, first, overlap, carry):
        """Take ownership of a fragment sitting on the seam's frame boundary."""
        # The probe decoded whole frames from the fragment's start, ending
        # where the carry ends.
        self._tail_shim = shim
        self._tail = _FrameAligned(track, self._layout.samples_per_frame,
                                   self._clamp - first + carry.shape[0])
        self._tail_first = first
        self._tail_overlap = overlap
        self._tail_position = self._clamp
        self._carry = carry

    def _skip_aligned(self, track, count):
        """Decode and throw away `count` samples, a whole number of frames.

        Every read this driver issues to a fragment covers whole frames, and
        that is not tidiness: libsndfile's mp3 output depends on where reads are
        broken. A read resumed anywhere but a frame boundary differs from an
        unbroken one by ~6e-8 from a few samples in and never converges back
        (benchmarks/mp3-driver-gpu/step1_segmentation.py). Frame-aligned reads
        are what make the fragment's decode identical to a continuous one.

        Deliberately not a seek, either: mpg123's seek leaves its synthesis
        state aligned differently again.
        """
        per_frame = self._layout.samples_per_frame
        if count % per_frame:
            raise ValueError('fragment reads must cover whole frames')
        step = per_frame * 910          # ~1M samples, still whole frames
        while count > 0:
            got = track.read(min(step, count), dtype='float32')
            if got.shape[0] == 0:
                raise EOFError('the fragment ended before the seam')
            count -= got.shape[0]

    def _read_fragment(self, n_samples):
        """`n_samples` from the fragment, out of the carry first.

        Only the seam produces a carry: the probe that lands the fragment on the
        clamp has to read whole frames to get there, so it overshoots, and what
        it overshot by is the first of the tail. Past that the fragment is read
        straight, ending wherever the caller's read ends -- which is what keeps
        the breaks in this decode in the same places as the breaks in a
        whole-file one.
        """
        carry = self._carry
        if carry is not None and carry.shape[0]:
            take = min(n_samples, carry.shape[0])
            head, self._carry = carry[:take], carry[take:]
            if take == n_samples:
                return head
            rest = self._tail.read(n_samples - take, dtype='float32')
            return head if rest.shape[0] == 0 else np.concatenate((head, rest))
        self._carry = None
        return self._tail.read(n_samples, dtype='float32')

    def _seek_tail(self, target):
        """Put the fragment's next sample at `target`.

        This is an ordinary libsndfile seek, and it needs no care at all:
        seeking to a position inside the fragment was measured to return exactly
        what seeking to the same position in the whole file returns, from either
        boundary. The boundary only matters when the tail is reached by reading
        into it, because then there is a decode in progress to continue.
        """
        self._carry = None
        self._tail.seek(target - self._tail_first)
        self._tail_position = target

    # Driver contract
    #
    def read(self, n_samples, dtype='float32', out=None):
        """Decode n_samples, optionally straight into a caller's buffer.

        `out` is what lets the helper decode directly into shared memory
        instead of into a fresh array it then copies -- one 88MB allocation
        and one 88MB memcpy saved per chunk at a 500s chunk length.
        """
        want = max(0, min(int(n_samples), self.frames - self._position))
        if self._layout is None:
            data = self._read_track(self._scanned, n_samples, dtype, out)
            self._position += data.shape[0]
            return data

        body_end = min(self._clamp, self.frames)
        n_body = max(0, min(want, body_end - self._position))
        n_tail = want - n_body

        if n_tail == 0:
            data = self._read_track(self._plain, n_body, dtype, out)
            self._position += data.shape[0]
            return data

        if n_body < _VERIFY_MINIMUM and self._position == self._seek_target:
            # A read that begins at or a handful of samples before the clamp
            # leaves nothing to check a boundary against. It does not need one:
            # nothing has been decoded since the seek, so the fragment can be
            # seeked to the same place and serve the whole read, and a seek into
            # the fragment returns what a seek into the whole file returns.
            data = self._read_seeked(want, dtype, out)
            if data is not None:
                self._position += data.shape[0]
                return data

        if n_body == 0:
            data = self._read_tail(n_tail, dtype, out)
            self._position += data.shape[0]
            return data

        return self._read_across(n_body, n_tail, dtype, out)

    def _read_seeked(self, want, dtype, out):
        """The whole read from the fragment, seeked to where the caller is.

        Returns None if the fragment does not reach back that far, which leaves
        the caller to stitch the read together instead.
        """
        if not self._ensure_tail_for_seek() or self._position < self._tail_first:
            return None
        try:
            self._seek_tail(self._position)
        except Exception:
            return None
        return self._hand_out(self._read_fragment(want), dtype, out)

    def _read_across(self, n_body, n_tail, dtype, out):
        """One read that crosses the clamp: body, then the seam, then the tail."""
        body = self._read_track(self._plain, n_body, dtype,
                                None if out is None else out[:n_body])
        self._position += body.shape[0]
        if body.shape[0] < n_body:
            # libsndfile stopped short of its own clamp; there is no seam to
            # cross and nothing sensible to stitch on.
            return body

        rest = None if out is None else out[n_body:n_body + n_tail]
        if self._ensure_tail(body):
            tail = self._read_tail(n_tail, dtype, rest)
        else:
            self._fall_back('neither frame boundary reproduced the body')
            tail = self._read_track(self._scanned, n_tail, dtype, rest)
        self._position += tail.shape[0]
        return self._join(out, body, tail, n_body)

    @staticmethod
    def _join(out, body, tail, n_body):
        if out is not None:
            return out[:n_body + tail.shape[0]]
        if tail.shape[0] == 0:
            return body
        return np.concatenate((body, tail))

    def _read_tail(self, n_samples, dtype, out):
        if not self._ensure_tail(None):
            self._fall_back('the tail fragment would not open')
            return self._read_track(self._scanned, n_samples, dtype, out)
        if self._tail_position != self._position:
            self._seek_tail(self._position)
        return self._hand_out(self._read_fragment(n_samples), dtype, out)

    def _hand_out(self, data, dtype, out):
        """Account for fragment samples and put them where the caller wants them.

        The fragment is always decoded as float32 and copied, rather than read
        into the caller's buffer: it is at most a few minutes of audio at the
        end of a file, so the copy the body read avoids is not worth arranging
        here.
        """
        self._tail_position += data.shape[0]
        if dtype != 'float32':
            data = data.astype(dtype)
        if out is None:
            return data
        out[:data.shape[0]] = data
        return out[:data.shape[0]]

    @staticmethod
    def _read_track(track, n_samples, dtype, out):
        if out is None:
            return track.read(n_samples, dtype=dtype)
        return track.read(n_samples, dtype=dtype, out=out)

    def seek(self, sample_index):
        target = max(0, min(int(sample_index), self.frames))
        if self._layout is None:
            self._position = self._scanned.seek(target)
            return self._position

        body_end = min(self._clamp, self.frames)
        self._seek_target = target
        if target <= body_end:
            self._plain.seek(target)
            # The boundary that continues a decode depends on the decode it is
            # continuing, so a fresh seek retires the one that was chosen for
            # the last. Re-choosing costs one small scan, and only happens on a
            # read that actually crosses the seam.
            self._close_tail()
        elif self._ensure_tail_for_seek():
            try:
                self._seek_tail(target)
            except Exception as e:
                self._fall_back(f'{type(e).__name__}: {e}')
                self._position = self._scanned.seek(target)
                return self._position
        else:
            self._fall_back('the tail fragment would not open')
            self._position = self._scanned.seek(target)
            return self._position

        self._position = target
        return self._position

    def tell(self):
        return self._position

    def close(self):
        self._close_tail()
        if self._plain is not None:
            self._plain.close()
            self._plain = None
        if self._scanned is not None:
            self._scanned.close()
            self._scanned = None
        self._close_shim()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


# Helper process
#
# The parent never decodes an mp3 itself when it can avoid it. A helper owns a
# LocalDriver and answers open/read/seek/tell over a Pipe; sample data comes
# back through shared memory, because a 200s chunk at 44.1kHz is 35MB and
# pickling that through a 64KB pipe would cost more than the decode.

class HelperError(RuntimeError):
    """A helper process failed to answer. The caller reopens in-process."""


def _attach_shm(name):
    """Attach to the parent's buffer without registering it for cleanup.

    track=False matters: a child that registers the segment will have its
    resource tracker unlink it on exit, destroying a buffer the parent still
    owns.
    """
    try:
        return shared_memory.SharedMemory(name=name, create=False, track=False)
    except TypeError:  # track= is 3.13+
        return shared_memory.SharedMemory(name=name, create=False)


def _helper_main(conn):
    """Child entry point. One open file at a time, for its whole lifetime."""
    track = None
    shm = None
    shm_name = None
    try:
        while True:
            try:
                message = conn.recv()
            except EOFError:
                return

            op = message[0]
            try:
                if op == 'open':
                    if track is not None:
                        track.close()
                        track = None
                    track = LocalDriver(message[1])
                    conn.send(('ok', track.samplerate, track.channels, track.frames))

                elif op == 'read':
                    _, n_samples, dtype, name, _ = message
                    if shm is None or shm_name != name:
                        if shm is not None:
                            shm.close()
                        shm = _attach_shm(name)
                        shm_name = name
                    # Decode straight into the shared segment. soundfile fills
                    # `out` in place and hands back a view of just the frames it
                    # actually read, so a short read at EOF still reports its
                    # true length without a second buffer.
                    channels = track.channels
                    shape = (n_samples,) if channels == 1 else (n_samples, channels)
                    view = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
                    data = track.read(n_samples, dtype=dtype, out=view)
                    frames = data.shape[0]
                    del view, data
                    conn.send(('ok', frames))

                elif op == 'seek':
                    conn.send(('ok', track.seek(message[1])))

                elif op == 'tell':
                    conn.send(('ok', track.tell()))

                elif op == 'close':
                    if track is not None:
                        track.close()
                        track = None
                    conn.send(('ok',))

                else:  # 'bye'
                    conn.send(('ok',))
                    return

            except Exception as e:
                conn.send(('err', f'{type(e).__name__}: {e}'))
    finally:
        if track is not None:
            try:
                track.close()
            except Exception:
                pass
        if shm is not None:
            shm.close()
        conn.close()


class _Helper:
    """Parent-side handle on one helper process."""

    def __init__(self):
        ctx = multiprocessing.get_context('spawn')
        self._conn, child_conn = ctx.Pipe(duplex=True)
        self._process = ctx.Process(target=_helper_main, args=(child_conn,), daemon=True)
        self._process.start()
        # The parent must drop its end or the pipe never reports EOF when the
        # child dies.
        child_conn.close()
        self._shm = None

    def alive(self):
        return self._process.is_alive()

    def call(self, *message):
        """Send one request and return the reply's payload tuple."""
        try:
            self._conn.send(message)
            if not self._conn.poll(REPLY_TIMEOUT_S):
                raise HelperError(f'helper did not answer {message[0]!r} '
                                  f'within {REPLY_TIMEOUT_S}s')
            reply = self._conn.recv()
        except HelperError:
            raise
        except Exception as e:
            raise HelperError(f'helper died during {message[0]!r}: '
                              f'{type(e).__name__}: {e}') from e
        if reply[0] != 'ok':
            # An error raised inside the child's LocalDriver, not a transport
            # failure -- the helper is still healthy.
            raise HelperError(reply[1])
        return reply[1:]

    def buffer(self, nbytes):
        """A shared buffer of at least nbytes, reused across reads."""
        if self._shm is not None and self._shm.size >= nbytes:
            return self._shm
        self._release_buffer()
        self._shm = shared_memory.SharedMemory(create=True, size=max(nbytes, 1))
        return self._shm

    def _release_buffer(self):
        if self._shm is None:
            return
        try:
            self._shm.close()
            self._shm.unlink()
        except Exception:
            pass
        self._shm = None

    def kill(self):
        self._release_buffer()
        try:
            self._conn.close()
        except Exception:
            pass
        if self._process.is_alive():
            self._process.terminate()
        self._process.join(timeout=5)

    def retire(self):
        """Ask the child to exit, then make sure it did."""
        try:
            self.call('bye')
        except HelperError:
            pass
        self.kill()


_pool_lock = threading.Lock()
_pool_idle = []
_pool_size = 0
_warned = set()


def _warn_once(key, message):
    if key in _warned:
        return
    _warned.add(key)
    # stderr rather than the worker log: drivers are built deep inside a
    # streamer and have no handle on the coordinator's logger. The desktop app
    # surfaces engine stderr in its log pane.
    print(f'WARNING: {message}', file=sys.stderr, flush=True)


def _acquire_helper():
    """An idle helper, a new one, or None if we should stay in-process."""
    global _pool_size
    with _pool_lock:
        if _pool_idle:
            return _pool_idle.pop()
        if _pool_size >= MAX_HELPERS:
            return None
        _pool_size += 1
    try:
        return _Helper()
    except Exception as e:
        with _pool_lock:
            _pool_size -= 1
        _warn_once(
            'no-helper',
            f'could not start an mp3 helper process ({type(e).__name__}: {e}); '
            'decoding mp3s in-process instead. Analyses with several streamers '
            'will be slower, because the mpg123 length scan holds the GIL.'
        )
        return None


def _release_helper(helper, healthy=True):
    global _pool_size
    if healthy and helper.alive():
        with _pool_lock:
            _pool_idle.append(helper)
        return
    helper.kill()
    with _pool_lock:
        _pool_size -= 1


@atexit.register
def _shutdown_helpers():
    with _pool_lock:
        idle, _pool_idle[:] = list(_pool_idle), []
    for helper in idle:
        helper.retire()


# How many Driver instances currently hold an open file. This is what 'auto'
# reads: a file opening while another is already open is a file whose scan
# would be contending for the GIL, and that is exactly when the helper pays
# for itself. A single-streamer run never sees a second open and so never
# spawns anything.
_live_lock = threading.Lock()
_live_open = 0


def _want_helper(contended, needs_scan):
    """Whether this open should go to a helper.

    `contended` is whether another file was already open when this one started
    opening -- read before the caller counts itself, or every open looks
    contended. `needs_scan` is whether this file will fall back to the
    whole-file scan, which is the only thing left that holds the GIL long
    enough to be worth a process boundary: a file on the tail-scan path decodes
    through libsndfile's own C, which releases it, and moving that into a helper
    only adds a pipe and a copy. Measured on the Solar Eclipse corpus, 8
    streamers, 500s chunks: 3462x in-process against 3402x through helpers.
    """
    mode = os.environ.get(ENV_HELPERS, 'auto').strip().lower()
    if mode in ('0', 'off', 'no', 'false', 'never'):
        return False
    if mode in ('1', 'on', 'yes', 'true', 'always'):
        return True
    return contended and needs_scan


class Driver:
    """The mp3 reader the driver map hands out.

    Presents the driver contract (README.md) over a LocalDriver, which usually
    lives right here: a file on the tail-scan path decodes through libsndfile's
    own C, which releases the GIL, so there is nothing to gain by moving it and
    a pipe and a copy to lose.

    A file that cannot take that path is a different matter. It falls back to
    the whole-file scan, whose virtual IO crosses into Python a few million
    times and holds the GIL against every other streamer for as long as it runs,
    and *that* is what the helper process is for. `read_layout` answers which
    kind of file this is before anything is opened, cheaply.

    A helper that dies or stops answering is not fatal: the file reopens
    in-process, seeks back to where it was, and the read is retried once.
    """

    def __init__(self, path):
        self.path_audio = path
        self._local = None
        self._helper = None
        self._position = 0

        with _live_lock:
            global _live_open
            was_contended = _live_open > 0
            _live_open += 1
        self._counted = True

        try:
            layout = read_layout(path)
            if _want_helper(was_contended, layout is None):
                self._open_helper(path)
            if self._helper is None:
                self._open_local(path, layout)
        except Exception:
            self._uncount()
            raise

    # Opening
    #
    def _open_helper(self, path):
        helper = _acquire_helper()
        if helper is None:
            return
        try:
            self.samplerate, self.channels, self.frames = helper.call('open', path)
        except HelperError as e:
            _release_helper(helper, healthy=False)
            _warn_once(
                'helper-open',
                f'mp3 helper process could not open {os.path.basename(path)} '
                f'({e}); opening it in-process instead.'
            )
            return
        self._helper = helper

    def _open_local(self, path, layout=_DISCOVER):
        self._local = LocalDriver(path, layout)
        self.samplerate = self._local.samplerate
        self.channels = self._local.channels
        self.frames = self._local.frames

    def _degrade(self, reason):
        """Give up on the helper and carry on in-process from where we were."""
        _warn_once(
            'helper-lost',
            f'mp3 helper process stopped answering ({reason}); '
            'reopening in-process and continuing.'
        )
        _release_helper(self._helper, healthy=False)
        self._helper = None
        self._open_local(self.path_audio)
        self._local.seek(self._position)

    # Driver contract
    #
    def read(self, n_samples, dtype='float32'):
        if self._helper is None:
            data = self._local.read(n_samples, dtype=dtype)
            self._position += data.shape[0]
            return data

        try:
            data = self._read_helper(n_samples, dtype)
        except HelperError as e:
            self._degrade(e)
            data = self._local.read(n_samples, dtype=dtype)

        self._position += data.shape[0]
        return data

    def _read_helper(self, n_samples, dtype):
        itemsize = np.dtype(dtype).itemsize
        nbytes = n_samples * max(self.channels, 1) * itemsize
        shm = self._helper.buffer(nbytes)

        (frames,) = self._helper.call('read', n_samples, dtype, shm.name, nbytes)

        shape = (frames,) if self.channels == 1 else (frames, self.channels)
        # Copy out: the buffer is reused by the next read, and a view into it
        # would keep the segment exported and block close().
        view = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        data = view.copy()
        del view
        return data

    def seek(self, sample_index):
        if self._helper is None:
            self._position = self._local.seek(sample_index)
            return self._position
        try:
            (position,) = self._helper.call('seek', sample_index)
        except HelperError as e:
            self._degrade(e)
            position = self._local.seek(sample_index)
        self._position = position
        return position

    def tell(self):
        if self._helper is None:
            return self._local.tell()
        try:
            (position,) = self._helper.call('tell')
        except HelperError as e:
            self._degrade(e)
            position = self._local.tell()
        self._position = position
        return position

    def close(self):
        if self._helper is not None:
            healthy = True
            try:
                self._helper.call('close')
            except HelperError:
                healthy = False
            _release_helper(self._helper, healthy=healthy)
            self._helper = None
        if self._local is not None:
            self._local.close()
            self._local = None
        self._uncount()

    def _uncount(self):
        if not self._counted:
            return
        self._counted = False
        with _live_lock:
            global _live_open
            _live_open -= 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
