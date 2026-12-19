# pyst2110

pyst2110 reads and writes the packet headers and session descriptions of
SMPTE ST 2110 video, so Python code that receives or sends an uncompressed
video flow over IP knows where each packet's pixels belong. It interprets
headers and never moves a pixel itself.

ST 2110 carries each video flow as a stream of RTP packets. RTP is the
real-time transport protocol, and RFC 4175 defines how its packets carry
uncompressed video. Each packet holds pieces of the picture, and a small
payload header says which row each piece belongs to and where along the
row it starts. Each flow has a session description (SDP), a short text
document that gives its destination address and picture format.
pyst2110 turns both into numbers a program can act on.

That role sits between two others, and the library stays out of both:

| Layer | Owns |
| --- | --- |
| A transport binding (a NIC binding, a socket, a capture file) | Moving bytes |
| **pyst2110** | RTP and RFC 4175 headers, geometry, SDP, ST 2110-21 timing |
| The consuming runtime | Pixels: packing, unpacking, color |

Because the library owns only the meaning of the headers, it needs no
vendor SDK, no network card, and no license. numpy is its only runtime
dependency, so it runs anywhere CI does.

## Installation

pyst2110 needs Python 3.12 or later. Add it to a project from PyPI:

```bash
uv add pyst2110
```

## Usage

Every function that reads packets takes a whole chunk of them at once, as
a two-dimensional `uint8` array with one row per packet. It returns one
array per header field. That is the shape a receiver with header-data
split already hands out, where the network card writes each packet's
headers and payload into separate buffers.

### Read a flow's description

Start from the SDP offer, which says where the flow is and what its
pictures look like:

```python
from pyst2110 import parse_sdp, parse_video_format

offer = open("flow.sdp").read()
flow = parse_sdp(offer)  # destination address, port, source filter
video = parse_video_format(offer)  # width, height, rate, sampling, depth
```

The format covers every sampling ST 2110-20 lists, at the bit depths its
tables give:

- RGB, YCbCr, CLYCbCr and ICtCp at 4:4:4, 4:2:2 and 4:2:0.
- XYZ.

The sample range a flow declares with `RANGE` is `video.range`, one of
`RANGES`. Like the colorimetry, the library carries it without
interpreting it.

### Place received packets

The RTP parse finds each packet's payload, and the payload parse reads the
row and sample position of every piece it holds:

```python
from pyst2110 import fits_raster, parse_payload_headers, parse_rtp, raster_offset

rtp = parse_rtp(packets)
payload = parse_payload_headers(packets, rtp.payload_offset)
fits = fits_raster(video, payload.line, payload.offset_samples)
starts = raster_offset(video, payload.line[fits], payload.offset_samples[fits])
```

Header fields come back as the wire declared them, because this is a
parse and not a filter. A packet is free to name a row outside the
picture, so `fits_raster` marks the pieces that land inside the flow's
raster, and a consumer places only those.

The offsets index a frame buffer of `frame_bytes(video)` octets. That
buffer holds the pgroups line after line, in wire order. A pgroup is the
smallest run of samples that ends on a byte boundary. A 4:2:0 pgroup spans
two rows, so one line of the buffer holds a pair of rows, and
`pgroup_rows` reports the two.

### Send a frame

Sending works the same way in reverse. The library builds a frame's
headers once for a format and payload size. After that, only the sequence
numbers and the media timestamp change from frame to frame, so each frame
restamps those two:

```python
from pyst2110 import FrameHeaders, choose_payload_size, format_sdp, max_payload_size

payload_size = choose_payload_size(video, max_payload_size(video))
frame = FrameHeaders(video, payload_size, ssrc=0x1234ABCD)
for index in range(frames):
    headers = frame.stamp(index)  # (packets, 20) uint8, one row per packet
    ...  # send each header with frame.frame_offset_octets
offer = format_sdp(flow, video, session_name="my sender")  # what was sent
```

`frame_offset_octets` says which octets of the frame buffer each packet
carries. Moving those octets is the consumer's job, as it is when
receiving.

`stamp` returns the same array every time and restamps it in place, which
keeps the loop from allocating a frame of headers per frame. As a result,
`headers` is valid only until the next `stamp`. If a caller queues two
frames at once, it copies the first.

### Write the offer

The offer that `format_sdp` writes carries the media type parameters that
ST 2110-20 section 7.2 and ST 2110-21 section 8.1 require of a sender.
Some of them depend on choices the caller makes:

- `TP` describes how the sender paces its packets. Pacing belongs to the
  transport rather than to this library, so the caller sets it with
  `sender_type=`. It defaults to the format's own `TP`, which is
  `2110TPN` when the parsed offer named none.
- A multicast `flow` names its sender, or the call passes
  `any_source=True`. The library refuses an offer that makes neither
  choice, because at least one transmit SDK refuses an offer that made it
  by accident.
- `session_name` defaults to the single space that RFC 4566 section 5.3
  prescribes for a session with no meaningful name.

Name the session whenever a sender reads the offer
back, because at
least one transmit SDK refuses the unnamed default. NVIDIA Rivermax
reports `'x=<token>' format not found` and fails to create the stream,
yet it accepts the same document once the session has a name.

### Describe a redundant pair

An ST 2022-7 redundant pair sends the same flow twice over separate
networks, and it is one offer rather than two. `format_dup_sdp` writes the
grouping that RFC 7104 defines: a session-level `a=group:DUP` over two
`m=video` blocks. Each block carries its own address and sender.
`parse_dup_sdp` reads both legs back, in the order the group names them:

```python
from pyst2110 import format_dup_sdp, parse_dup_sdp

offer = format_dup_sdp(red, blue, video, session_name="my sender")
first, second = parse_dup_sdp(offer)
```

The library refuses a document whose `DUP` tags and media blocks
disagree, rather than read it as a single-leg offer. For the same reason,
`parse_sdp` refuses a grouped offer. Otherwise a sender that emitted one
leg where two were meant would send unprotected video and report success.

### Describe a divided picture

SMPTE RP 2110-23 carries one large picture as four or sixteen ST 2110-20
flows, each holding a sub-image. The group names its division:
`a=group:MULTI-2SI` for two-sample interleave, or `a=group:MULTI-SD` for
square division. This is also one offer. `format_group_sdp` writes the
group from the flows and the sub-image format they share, and
`parse_group_sdp` reads it back:

```python
from pyst2110 import format_group_sdp, parse_group_sdp, to_essence

offer = format_group_sdp(flows, sub_image, session_name="my sender")
group = parse_group_sdp(offer)  # division, flows in order, sub-image format
raster = {
    "width": group.essence_width,
    "height": group.essence_height,
    "division": group.division,
    "count": len(group.flows),
}
x, y = to_essence(2, columns, row, **raster)  # where flow 2's pixels sit
```

`constituent_sdps` returns each flow's own single-flow offer, which RP
2110-23 section 5.3 asks a sender to provide beside the group. A controller
that routes one flow at a time reads that offer with `parse_sdp`.

`parse_sdp` and `parse_video_format` refuse a group document and name
`parse_group_sdp` in the error. A single flow read alone is only a part of
the picture, so treating it as the whole would be wrong.

`pyst2110.division` maps pixels of the whole picture to pixels of each
flow and back, in closed form over coordinate arrays. Its `split` and
`reassemble` functions are the reference that a faster gather is checked
against. The library refuses by name the time-based `PHASED` division.

ST 2022-7 over a group sends each flow of the divided picture twice.
`format_redundant_group_sdp` writes the offer from a primary and a
secondary set of flows, and `parse_redundant_group_sdp` returns the two
groups, primary first.

## API

The top-level package re-exports every public name, and the docstrings
there are the authority. `help(pyst2110)` is the index.

Both the receive and the send paths are built. They cover:

- SDP parsing and writing, for the single-leg offer, the ST 2022-7 pair
  and the RP 2110-23 group.
- The RP 2110-23 division mapping.
- The RTP header parse of RFC 3550, and the RFC 4175 payload headers.
- Format geometry.
- Sequence and frame tracking.
- The transmit header block.
- The ST 2022-7 reconstruction of one flow from two legs.
- The ST 2110-21 timing model: read schedules, sender limits, and the two
  leaky buckets that judge when a capture's packets left the sender.

[ROADMAP.md](ROADMAP.md) lists what is not built yet.

## Development

The design lives in three documents. [REQUIREMENTS.md](REQUIREMENTS.md)
states the problem, [SPEC.md](SPEC.md) records the design and its
rationale, and [ROADMAP.md](ROADMAP.md) tracks the work that remains.

To run the checks CI runs, at CI's tool versions, use `bfh-check`:

```bash
uvx --from "git+https://github.com/repentsinner/bug-free-happiness@v0.10.0#subdirectory=.github/tools/python" bfh-check
```

It runs `uv sync --locked`, ruff's lint and format checks, pyright, and
pytest. Its release is the one that `.github/workflows/quality.yml` pins.

`tests/test_properties.py` checks the parsers and round trips on inputs
that Hypothesis generates. CI draws 100 examples for each property. For a
longer local search, which draws 10,000, run:

```bash
HYPOTHESIS_PROFILE=thorough uv run pytest tests/test_properties.py
```

On a pull request that changes `src/pyst2110/`, the advisory `mutation`
workflow mutates the modules the change touched, on both the base branch
and the change. Its job summary lists each mutant that the change's tests
let survive. To run the same report locally across every module and every
core:

```bash
uv run --group mutation python tools/mutation_report.py run \
    _chunk _layout division framing geometry payload redundancy rtp sdp timing transmit \
    --out survivors.json
```

## License

MIT. See [LICENSE](LICENSE). The standards this library implements are
public, and an implementation of them should be too.
