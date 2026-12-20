# pyst2110 — Roadmap

Derived from [SPEC.md](SPEC.md). Sections are in build-dependency order.
Completed work is removed; presence here means the work is not done.

## An offer that states its clock §road:sdp-clock

The emitted offer carries no `a=ts-refclk` and no `a=mediaclk`, which
ST 2110-10 sections 8.2 and 8.3 require of every stream description, and
the parse reads neither (§spec:sdp).

### The clock a caller states §road:sdp-clock-write

Add the reference and media clock values and write both lines in every
media section `format_sdp`, `format_dup_sdp` and the group writers emit,
warning where a caller states none, in `src/pyst2110/sdp.py` (§spec:sdp).

### A clock stated on a written document §road:sdp-clock-restate

Return a written document with each media section's two clock lines
replaced by a clock given, in `src/pyst2110/sdp.py` (§spec:sdp). Depends
on §road:sdp-clock-write.

### The clock read back §road:sdp-clock-read

Read each media section's clock into the same values from every parse in
`src/pyst2110/sdp.py`, warning where a section states none and marking a
reference form outside ST 2110-10's three (§spec:sdp). Depends on
§road:sdp-clock-write.

**Verify:** Format a single offer, a redundant pair and a four-constituent
group with a grandmaster identity and domain 127, and confirm every media
section carries `a=ts-refclk:ptp=IEEE1588-2008:` with that identity and
domain and `a=mediaclk:direct=0`. Format one with a port's MAC address and
confirm `a=ts-refclk:localmac=`. Format one with no clock and confirm an
`SdpConformanceWarning` naming sections 8.2 and 8.3 and an offer carrying
neither line. Restate the first offer with another grandmaster and confirm
only the two lines of each section changed. Parse each back and confirm
the clock equals the one written. Parse an offer whose reference is
`ntp=` and confirm the text is kept and marked unrecognised.

## A frame that lost its marker §road:unmarked-frame-end

A hole that takes a marker merges two frames into one, and the frame
tracker ends a frame on the marker alone (§spec:rtp).

### The frame tracker ends a frame on its timestamp §road:timestamp-frame-end

End a frame where the RTP timestamp moves forward with no marker before
it, count the end as unmarked, and begin nothing on an earlier timestamp,
in `src/pyst2110/framing.py` and the timing model's frame split in
`src/pyst2110/timing.py` (§spec:rtp, §spec:timing).

**Verify:** Feed the frame tracker three frames with the second frame's
marker packet removed, and confirm it reports three frames and one
unmarked end where it reported two frames before. Feed it a frame with one
packet of the previous timestamp arriving late and confirm no frame
begins there. Run `measure` over the same three frames and confirm no
frame reads as overfilled. Confirm an interlaced flow still counts two
fields a frame.

## Conformance of what is read §road:sdp-conformance

The video format parse says when it tolerates a missing rtpmap, and takes
an offer's other gaps without a word, and the format drops the transfer
characteristic an offer names (§spec:sdp).

### The transfer characteristic carried §road:sdp-tcs

Carry `TCS` on the video format in `src/pyst2110/sdp.py`, read with `SDR`
for an offer that omits it, written only where it differs, and counted
with colorimetry when the writer chooses `SSN` (§spec:sdp).

### Every tolerated gap said, every unsafe one refused §road:sdp-tolerated-gaps

`parse_video_format` in `src/pyst2110/sdp.py` fills in parameters
ST 2110-20 section 7.2 and ST 2110-21 section 8.1 require of a sender: a
missing `TP` reads as Narrow and a missing `colorimetry` as `UNSPECIFIED`,
and `PM` and `SSN` are never read. Each has one reading, and shall be taken
with an `SdpConformanceWarning` naming it. Two have none: a missing `depth`
reads as 10 and a missing `sampling` as the empty string, and a guessed
depth sizes every row wrong, so both shall be refused.

**Verify:** Parse an offer carrying `TCS=PQ`, format it back and confirm
the parameter survives; parse one with no `TCS` and confirm the format
reads `SDR` and the offer written back carries no `TCS`. Confirm a group
whose constituents differ in `TCS` is still refused. An offer missing each
of `TP`, `colorimetry`, `PM` and `SSN`
parses with one `SdpConformanceWarning` naming it; one missing `depth` or
`sampling` raises naming it; and every fixture in the suite parses under the
suite's error filter, given what it lacked.

## Evidence from the wire §road:wire-evidence

One capture from a commercial sender holds sequence numbers and arrival
times alone, and the timing measurement is tested against loops written
from the same reading of ST 2110-21 (§spec:testing).

### A capture with its headers §road:header-capture

Add a capture of a commercial sender that keeps each packet's RTP and
payload header octets to `tests/captures/`, with its provenance inside the
file, and parse it in `tests/test_path_equality.py` with no header rebuilt
(§spec:testing). Blocked — needs a capture taken by a transport that
keeps the header octets. Unblocked when one is recorded.

### The measurement beside an independent analyser §road:analyser-cross-check

Record an independent analyser's reading of the same capture in the
fixture's provenance and assert that `measure` agrees with it, in
`tests/test_timing.py` (§spec:testing, §spec:timing). Depends on
§road:header-capture.

**Verify:** Run the suite and confirm the capture's packets parse from
their own header octets, that a share of them carry two segments, and that
every descriptor places inside the raster the capture's offer names.
Confirm the fixture names the analyser and its version, and that the peak
`C_INST`, the peak `VRX` and the sender type `measure` reports equal the
analyser's within the resolution it states.

## Key signals §road:key-signals

### Key pgroup geometry §road:key-geometry

Add ST 2110-20 Table 4 to the sampling-to-pgroup map in
`src/pyst2110/geometry.py`, so line length, payload sizing, packet counts,
placement and `FrameHeaders` all carry a `sampling=KEY` flow
(§spec:key-signals).

### Key offer constraints §road:key-offer

Refuse a mismatched key offer in `src/pyst2110/sdp.py` on both paths — a
`sampling=KEY` flow declaring any colorimetry but `ALPHA`, and an `ALPHA`
colorimetry on any other sampling (§spec:key-signals). Depends on
§road:key-geometry.

**Verify:** A 1920x1080 10-bit `KEY` flow at 60 fps reports a `(5, 4)`
pgroup, a chosen payload of 1200 octets, two packets a line and 2160 a
frame, and `FrameHeaders` builds and stamps that block. Its emitted offer
carries `sampling=KEY`, `colorimetry=ALPHA` and `SSN=ST2110-20:2022`, and
no TCS. The same format declaring `colorimetry=BT709` is refused naming
the parameter.

## The conforming fast path §road:fast-path

The parse chooses between a column read and the general walk from the chunk's
own bytes, and the two agree field for field under a CI gate
(§spec:conforming-fast-path). Measured at 360.8 ns a packet against 29.9 on a
4096-packet chunk — 6.23 ms of a 2160p60 frame period against 0.52.

### What the column read left behind §road:fast-path-second-pass

Take the remaining per-chunk waste the fast path exposed, in
`src/pyst2110/rtp.py`, `src/pyst2110/payload.py`, `src/pyst2110/framing.py` and
`src/pyst2110/_chunk.py` (§spec:conforming-fast-path, §spec:interface-shape).
Measured on a 4096-packet chunk, each independently:

- A thirty-two-bit field read as two sixteen-bit columns, where the chunk views
  as `>u4` for nothing: `parse_rtp` fast 15.0 to 10.3 ns a packet.
- `SequenceTracker.observe` has no conforming case of its own — a gapless chunk
  still makes three bool passes, a masked subtract, a `flatnonzero` and a
  `cumsum`, where every step being one makes the span update closed-form:
  50.4 to 15.5 us a chunk.
- The general path's post-loop work scales with `max_segments` rather than with
  the segments the loop reached, and materializes a `count x max_segments`
  index array to mask it down again: 265 to 119 ns a packet.
- `frame_boundaries` still shifts by one with the `np.concatenate` the tracker
  stopped using, and `FrameTracker.observe` copies a `cumsum` that is already
  int64.
- With no sizes, `limits` fills and scans a 32 KiB constant array so
  `_conforming` can read one number off it.

**Measure in place, not in isolation.** A reduction that replaced a mask and
`.any()` on the offset column benchmarked faster alone and made the fast path
twice as slow in situ — numpy's reduction over a big-endian strided column is
the unbuffered loop. Every item above is quoted from an isolated measurement
and shall be re-measured through `tools/parse-benchmark.py` before it lands.

### Returns the caller borrows §road:fast-path-borrowed-returns

Let a caller hand the parse the arrays to fill, so a steady-state receiver
allocates nothing per chunk, in `src/pyst2110/rtp.py` and
`src/pyst2110/payload.py` (§spec:conforming-fast-path). Blocked on a spec
paragraph and a consumer audit, not on the code: the returns are owned by the
caller today, and §req:users names capture-analysis scripts that hold arrays
across calls. The one surveyed consumer's `FrameAssembler` rescales every
field into new arrays inside the same call, so a borrowed contract would suit
it — one consumer is not the audit.

**Verify:** A receive loop over a hundred chunks allocates no per-chunk array
after the first, and every existing caller reads the same values it reads
today.

## ST 2022-7 on a frame path §road:redundancy-cost

`redundancy.reconstruct` costs 235.3 ns a packet — 963.8 us for a 4096-packet
dual-leg chunk, and 4.07 ms of a 2160p60 frame period — measured against this
tree at 2026-08-28, with a 600-packet hole in one leg reading 3.88 ms. That is
the order `parse_payload_headers` was at before §spec:conforming-fast-path, on
a function nothing has looked at.

**Not a regression and not yet a fault.** No consumer calls it per chunk
today, so nothing is paying this. What makes it worth a section rather than a
Future bullet is that a consumer is coming: dual-leg ST 2022-7 reception is
specified downstream, and paired-leg senders already exist on a test bench, so
the first dual-leg receiver walks into a frame budget a quarter spent before it
places a pixel. §req:priorities is the standing obligation — a parse is fast
enough for the frame budget — and §spec:redundancy states the arithmetic
without stating its cost, which is the gap a `/compose:plan` pass should
close before this is built.

**Where the time goes is unknown.** The figure is a measurement and the cause
is not: nobody has profiled it, and the fast path's own lesson is that the
obvious candidate can be wrong in place — a reduction that benchmarked faster
in isolation halved the column read's speed in situ. Profile before
prescribing, and re-measure through the benchmark.

### The reconstruction inside the frame budget §road:redundancy-in-budget

Bring `redundancy.reconstruct` to the order the chunk parse now runs at, in
`src/pyst2110/redundancy.py` (§spec:redundancy, §req:priorities). Profile
first: the cost is measured and its cause is not.

### The benchmark covers the pair §road:redundancy-benchmark

Extend `tools/parse-benchmark.py` to time a dual-leg chunk beside the single
parses it already reports, so a second host confirms or contradicts the figure
above rather than taking it (§spec:redundancy). Depends on
§road:redundancy-in-budget for something to report.

**Verify:** Run the benchmark on a host and confirm it reports the pair beside
the parses, and that reconstruction has left the hundreds of nanoseconds a
packet. Feed `reconstruct` two legs sharing no sequence range and confirm it
still refuses rather than reporting total loss on both, and two legs where one
carries a number twice and confirm the earliest arrival is still the one kept
— the arithmetic §spec:redundancy fixes does not move because it got faster.
Feed it the `convertip-2022-7-outage` capture and confirm the pair's reported
loss, and the path differential, are what they were before.

## Packing modes §road:packing-modes

The builder emits the line-tiling subset of General Packing Mode and
nothing else; the parse reads both modes. A paced transmitter that has to
choose its packet count for a rate limiter's lattice, and a receiver test
that has to see a commercial sender's straddling packets, both wait on the
rest (§spec:packing-modes).

### The frame layout §road:frame-layout

Compute a frame's per-packet segments, header lengths and sample counts for
any pgroup-multiple payload in General Packing Mode and for the fixed block
size in Block Packing Mode, in `src/pyst2110/geometry.py`
(§spec:packing-modes, §spec:geometry).

### Headers for a straddling packet §road:multi-srd-headers

Build and stamp a header block from a layout in `src/pyst2110/transmit.py`
— the continuation bit, a header length per packet, a short final packet —
byte-identical to today's block for a tiling payload (§spec:packing-modes,
§spec:transmit-headers). Depends on §road:frame-layout.

### The offer names the mode §road:packing-mode-offer

Write `PM=2110BPM` for a block-mode layout and `PM=2110GPM` otherwise in
`src/pyst2110/sdp.py`, and read both back (§spec:packing-modes, §spec:sdp).
Depends on §road:multi-srd-headers.

**Verify:** Build a 2160p60 YCbCr-4:2:2 10-bit layout at 1370 sample octets
and confirm 15,136 packets a frame, about a seventh of them two-segment
with the first segment marked continued, and the last packet short. Stamp
it, parse the block with `parse_payload_headers` given the payload buffer,
and confirm every descriptor places inside the raster and the segments
cover every row exactly once. Build the block-mode layout at the standard
UDP limit and confirm 1260 sample octets a packet and `PM=2110BPM` in the
offer. Build 1080p59.94 at 1200 octets and confirm the block is byte for
byte the one emitted before this section.

## Future §road:future

- **ipmx**: IPMX is ST 2110 with a different SDP profile and variable
  frame rates. The header layouts are unchanged; the geometry and SDP
  parsing are what would move.
- **st-2110-30-and-40**: audio and ancillary data. Different payload
  headers, same RTP and the same array-shaped interface.
- **float-formats**: `depth=16f` is half-float, section 7.4.2, sharing
  16-bit's pgroup — and `src/pyst2110/sdp.py` refuses it twice over, in
  `int()` on the way in and against the depths it permits on the way out,
  so it needs a depth that is not an integer as much as a table entry.
  `sampling=KEY` left this bullet for §road:key-signals.
- **timing-psf-and-field-pairing**: what §spec:timing defers. The
  `segmented` SDP parameter of ST 2110-20 is not parsed, so PsF reads as
  interlaced — which Table 1's 1125-line row covers — rather than as the
  segment schedule it is; and an interlaced capture that opens mid-frame
  pairs fields by arrival order unless the caller supplies the F bit.
- **phased-groups**: RP 2110-23's `PHASED` division, a high-frame-rate
  essence carried as lower-rate phases with differing RTP timestamps.
  §spec:multi-stream refuses it by name until something asks for it.
- **partial-pgroup-widths**: ST 2110-20 section 6.2.1 permits a row whose
  width is not a whole number of pgroups, the sender filling the final
  pgroup's spare positions with zero and the SRD Length counting the fill.
  `src/pyst2110/geometry.py` refuses such a width for every sampling,
  because the line length every formula shares would round up rather than
  divide (§spec:geometry).
- **compressed-2110-22**: JPEG XS carries its own payload header
  (RFC 9134) and no raster geometry, so it shares only the RTP parse.
