"""Reading an RP 2110-23 group as one offer (SPEC §spec:multi-stream).

The reference documents are SMPTE RP 2110-23:2019's own Annex B and Annex E
examples, transcribed by hand. The PDF wraps each fmtp line across three and
spaces every record with a blank line, and prints the SSN value between
typographic quotes; the transcription joins each fmtp line, drops the blank
lines and the quotes, and changes nothing else — the annexes' missing ``t=``
line and ``TP`` parameter included.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from fractions import Fraction

import pytest

from pyst2110.division import MULTI_2SI, MULTI_SD
from pyst2110.sdp import (
    SdpConformanceWarning,
    SdpFlow,
    SdpGroup,
    SdpVideo,
    constituent_sdps,
    format_group_sdp,
    format_redundant_group_sdp,
    parse_dup_sdp,
    parse_group_sdp,
    parse_redundant_group_sdp,
    parse_sdp,
    parse_video_format,
)

_ANNEX_FMTP = (
    "a=fmtp:112 sampling=YCbCr-4:2:2; width=1920; height=1080; "
    "exactframerate=60000/1001; depth=10; TCS=SDR; colorimetry=BT709; "
    "PM=2110GPM; SSN=ST2110-20:2017"
)


def _annex_block(tag: str, address: str) -> str:
    return (
        "m=video 30000 RTP/AVP 112\n"
        f"c=IN IP4 {address}\n"
        "a=rtpmap:112 raw/90000\n"
        f"{_ANNEX_FMTP}\n"
        f"a=mid:{tag}\n"
    )


_ANNEX_HEADER = "v=0\no=- 0 0 IN IP4 10.200.8.2\ns=Video 1\n"


def _annex(semantics: str, count: int) -> str:
    tags = [str(number) for number in range(1, count + 1)]
    return (
        _ANNEX_HEADER
        + f"a=group:{semantics} {' '.join(tags)}\n"
        + "".join(
            _annex_block(tag, f"239.252.0.{index}") for index, tag in enumerate(tags)
        )
    )


# RP 2110-23 Annex B: a 2160p59.94 UHD signal sent as four 2SI streams.
_ANNEX_B = _annex("MULTI-2SI", 4)
# Annex E: a 4320p59.94 signal sent as sixteen 2SI streams.
_ANNEX_E = _annex("MULTI-2SI", 16)


def test_annex_b_reads_as_four_2si_constituents_of_a_2160_line_essence():
    group = parse_group_sdp(_ANNEX_B)
    assert group.division == MULTI_2SI
    assert group.flows == tuple(
        SdpFlow(f"239.252.0.{index}", 30000) for index in range(4)
    )
    assert (group.video.width, group.video.height) == (1920, 1080)
    assert group.video.frame_rate == Fraction(60000, 1001)
    assert group.video.sampling == "YCbCr-4:2:2"
    assert group.video.colorimetry == "BT709"
    assert (group.essence_width, group.essence_height) == (3840, 2160)


def test_annex_e_reads_as_sixteen_constituents_of_a_4320_line_essence():
    group = parse_group_sdp(_ANNEX_E)
    assert len(group.flows) == 16
    assert group.flows[15] == SdpFlow("239.252.0.15", 30000)
    assert (group.essence_width, group.essence_height) == (7680, 4320)


def test_square_division_reads_as_its_own_division():
    assert parse_group_sdp(_annex("MULTI-SD", 4)).division == MULTI_SD


def test_constituents_come_back_in_group_order_not_document_order():
    blocks = [_annex_block(str(n), f"239.252.0.{n}") for n in (1, 2, 3, 4)]
    text = _ANNEX_HEADER + "a=group:MULTI-2SI 1 2 3 4\n" + "".join(blocks[::-1])
    assert [flow.destination_ip for flow in parse_group_sdp(text).flows] == [
        "239.252.0.1",
        "239.252.0.2",
        "239.252.0.3",
        "239.252.0.4",
    ]


def test_tags_that_are_not_numbers_take_their_number_from_their_position():
    tags = ["Q1", "Q2", "Q3", "Q4"]
    text = (
        _ANNEX_HEADER
        + f"a=group:MULTI-2SI {' '.join(tags)}\n"
        + "".join(_annex_block(tag, f"239.252.0.{n}") for n, tag in enumerate(tags))
    )
    assert parse_group_sdp(text).flows[3].destination_ip == "239.252.0.3"


def test_a_numbered_tag_out_of_its_position_is_refused():
    """The RP writes constituent n's tag as n; a document numbering a block
    one thing and placing it another says two things about which sub-image
    the flow carries."""
    text = _ANNEX_B.replace("MULTI-2SI 1 2 3 4", "MULTI-2SI 2 1 3 4")
    with pytest.raises(ValueError, match="position"):
        parse_group_sdp(text)


@pytest.mark.parametrize("count", [2, 3, 8])
def test_a_group_of_a_count_the_rp_does_not_define_is_refused(count: int):
    with pytest.raises(ValueError, match="4 or 16"):
        parse_group_sdp(_annex("MULTI-2SI", count))


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [
        ("width=1920", "width=1280", "width"),
        ("height=1080", "height=720", "height"),
        ("depth=10", "depth=12", "depth"),
        ("sampling=YCbCr-4:2:2", "sampling=RGB", "sampling"),
        ("exactframerate=60000/1001", "exactframerate=50", "frame rate"),
        ("colorimetry=BT709", "colorimetry=BT2020", "colorimetry"),
        ("TCS=SDR", "TCS=PQ", "TCS"),
        ("TCS=SDR", "TCS=SDR; RANGE=FULL", "range"),
    ],
)
def test_constituents_of_unequal_format_are_refused(old: str, new: str, named: str):
    """The division assumes equal sub-images; an essence assembled from
    unequal ones has no defined raster."""
    blocks = _ANNEX_B.split("m=video")
    blocks[3] = blocks[3].replace(old, new)
    with pytest.raises(ValueError, match=named):
        parse_group_sdp("m=video".join(blocks))


def test_a_constituent_spelling_out_the_default_range_agrees_with_one_omitting_it():
    """ST 2110-20 section 7.3: an absent RANGE is NARROW, so the two
    constituents declare one range."""
    blocks = _ANNEX_B.split("m=video")
    blocks[3] = blocks[3].replace("TCS=SDR", "TCS=SDR; RANGE=NARROW")
    assert parse_group_sdp("m=video".join(blocks)).video.range == "NARROW"


def test_constituents_carrying_one_range_read_as_that_range():
    group = parse_group_sdp(_ANNEX_B.replace("TCS=SDR", "TCS=SDR; RANGE=FULL"))
    assert group.video.range == "FULL"


def test_interlaced_constituents_are_refused():
    text = _ANNEX_B.replace("SSN=ST2110-20:2017", "SSN=ST2110-20:2017; interlace")
    with pytest.raises(ValueError, match="interlace"):
        parse_group_sdp(text)


def test_a_sub_image_two_sample_interleave_cannot_have_come_from_is_refused():
    """An odd sub-image width is a split of no essence: interleave deals
    whole pixel pairs."""
    text = _ANNEX_B.replace("width=1920", "width=1919")
    with pytest.raises(ValueError, match="divide"):
        parse_group_sdp(text)


def test_the_temporal_division_is_refused_by_name():
    """Annex A's six-phase 720p300 document: phases carry differing RTP
    timestamps, a frame schedule this library has no model of."""
    with pytest.raises(ValueError, match="PHASED"):
        parse_group_sdp(_annex("PHASED", 6))


# RP 2110-23 Annex D, reduced to its session lines: ST 2022-7 over a group is
# a primary and a secondary group line and a DUP line per constituent.
_ANNEX_D = (
    _ANNEX_HEADER
    + "a=group:MULTI-SD 1P 2P 3P 4P\n"
    + "a=group:MULTI-SD 1S 2S 3S 4S\n"
    + "".join(f"a=group:DUP {n}P {n}S\n" for n in range(1, 5))
    + "".join(_annex_block(f"{n}P", f"239.252.0.{n - 1}") for n in range(1, 5))
    + "".join(_annex_block(f"{n}S", f"239.252.1.{n - 1}") for n in range(1, 5))
)


def test_a_redundant_group_is_refused_by_name():
    with pytest.raises(ValueError, match="2022-7"):
        parse_group_sdp(_ANNEX_D)


def test_the_pair_parse_refuses_a_redundant_group_too():
    """Half of that document is a pair and half a group, and neither parse
    reads the whole."""
    with pytest.raises(ValueError, match="RP 2110-23"):
        parse_dup_sdp(_ANNEX_D)


@pytest.mark.parametrize("parse", [parse_sdp, parse_video_format])
def test_the_single_flow_parses_refuse_a_group_naming_the_group_parse(parse):
    """Read as one flow, a four-way offer is a quarter of an essence joined
    with success reported."""
    with pytest.raises(ValueError, match="parse_group_sdp"):
        parse(_ANNEX_B)


def test_a_single_flow_offer_is_not_a_group():
    single = _ANNEX_HEADER + _annex_block("1", "239.252.0.0")
    with pytest.raises(ValueError, match="parse_sdp"):
        parse_group_sdp(single)


def test_a_tag_naming_no_media_block_is_refused():
    text = _ANNEX_B.replace("a=mid:4", "a=mid:5")
    with pytest.raises(ValueError, match="'4'"):
        parse_group_sdp(text)


def test_a_media_block_the_group_does_not_name_is_refused():
    text = _ANNEX_B + _annex_block("5", "239.252.0.9")
    with pytest.raises(ValueError, match="5 'm=video' blocks"):
        parse_group_sdp(text)


def test_two_constituents_naming_one_address_port_and_sender_are_refused():
    """No receiver can tell the two flows apart."""
    text = _ANNEX_B.replace("239.252.0.1\n", "239.252.0.0\n")
    with pytest.raises(ValueError, match="cannot tell"):
        parse_group_sdp(text)


def test_constituents_sharing_a_multicast_address_on_distinct_ports_warn():
    """Section 5.6 binds a sender to a distinct multicast address each; two
    flows on distinct ports are still two flows, so the read goes on."""
    blocks = _ANNEX_B.split("m=video")
    blocks[2] = (
        blocks[2].replace(" 30000 ", " 30002 ").replace("239.252.0.1", "239.252.0.0")
    )
    with pytest.warns(SdpConformanceWarning, match=r"5\.6"):
        group = parse_group_sdp("m=video".join(blocks))
    assert group.flows[1] == SdpFlow("239.252.0.0", 30002)


def test_constituents_of_differing_troff_warn_and_read_the_first():
    """Section 5.5 binds a sender to one TRoffset for every constituent."""
    blocks = _ANNEX_B.split("m=video")
    blocks[1] = blocks[1].replace("SSN=ST2110-20:2017", "SSN=ST2110-20:2017; TROFF=40")
    with pytest.warns(SdpConformanceWarning, match="TROFF"):
        group = parse_group_sdp("m=video".join(blocks))
    assert group.video.tr_offset_us == 40


def test_a_constituent_without_its_own_fmtp_line_is_named_by_its_tag():
    text = _ANNEX_B.replace(_ANNEX_FMTP + "\na=mid:3", "a=mid:3")
    with pytest.raises(ValueError, match="'3'"):
        parse_group_sdp(text)


# The written direction. A four-way group of a 7680x4320 essence: each
# constituent a 3840x2160 sub-image on its own multicast address from one
# sender. The group line is session-level, so RFC 4566 section 5 puts it after
# t= and before the first media section; RP 2110-23 section 5.3 ends each
# constituent's block with its a=mid:, and numbers the tags 1 to N.
_SENDER = "192.0.2.1"
_FLOWS = tuple(SdpFlow(f"239.10.0.{n}", 20000, _SENDER) for n in range(1, 5))
_SUB_IMAGE = SdpVideo(
    width=3840,
    height=2160,
    frame_rate=Fraction(60000, 1001),
    depth=10,
    sampling="YCbCr-4:2:2",
    colorimetry="BT709",
)
_SUB_IMAGE_FMTP = (
    "a=fmtp:96 sampling=YCbCr-4:2:2; width=3840; height=2160; "
    "exactframerate=60000/1001; depth=10; colorimetry=BT709; PM=2110GPM; "
    "SSN=ST2110-20:2017; TP=2110TPN"
)
_GROUP_OFFER_LINES = [
    "v=0",
    f"o=- 0 0 IN IP4 {_SENDER}",
    "s= ",
    "t=0 0",
    "a=group:MULTI-2SI 1 2 3 4",
] + [
    line
    for n in range(1, 5)
    for line in (
        "m=video 20000 RTP/AVP 96",
        f"c=IN IP4 239.10.0.{n}/64",
        f"a=source-filter: incl IN IP4 239.10.0.{n} {_SENDER}",
        "a=rtpmap:96 raw/90000",
        _SUB_IMAGE_FMTP,
        f"a=mid:{n}",
    )
]


def test_an_emitted_group_is_the_document_rp_2110_23_describes():
    assert format_group_sdp(_FLOWS, _SUB_IMAGE) == "".join(
        f"{line}\r\n" for line in _GROUP_OFFER_LINES
    )


def test_square_division_is_written_only_when_named():
    text = format_group_sdp(_FLOWS, _SUB_IMAGE, division=MULTI_SD)
    assert "a=group:MULTI-SD 1 2 3 4\r\n" in text


def test_every_constituent_carries_one_troff():
    """RP 2110-23 section 5.5: one TRoffset for every constituent."""
    text = format_group_sdp(_FLOWS, replace(_SUB_IMAGE, tr_offset_us=40))
    fmtp = [line for line in text.split("\r\n") if line.startswith("a=fmtp:")]
    assert len(fmtp) == 4
    assert all("; TROFF=40" in line for line in fmtp)


@pytest.mark.parametrize("division", [MULTI_2SI, MULTI_SD])
@pytest.mark.parametrize("count", [4, 16])
def test_an_emitted_group_parses_back_to_the_flows_format_and_division(
    division: str, count: int
):
    """The additional property, not the evidence: reader and writer agree,
    here over a 7680x4320 essence at both divisions and both counts."""
    side = 2 if count == 4 else 4
    flows = tuple(SdpFlow(f"239.10.0.{n}", 20000, _SENDER) for n in range(count))
    video = replace(_SUB_IMAGE, width=7680 // side, height=4320 // side)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SdpConformanceWarning)
        group = parse_group_sdp(format_group_sdp(flows, video, division=division))
    assert group == SdpGroup(division, flows, video)
    assert (group.essence_width, group.essence_height) == (7680, 4320)


@pytest.mark.parametrize("parse", [parse_sdp, parse_video_format])
def test_a_written_group_is_refused_by_the_single_flow_parses(parse):
    with pytest.raises(ValueError, match="parse_group_sdp"):
        parse(format_group_sdp(_FLOWS, _SUB_IMAGE))


def test_a_group_of_a_count_the_rp_does_not_define_is_not_written():
    with pytest.raises(ValueError, match="4 or 16"):
        format_group_sdp(_FLOWS[:3], _SUB_IMAGE)


def test_the_temporal_division_is_not_written():
    with pytest.raises(ValueError, match="PHASED"):
        format_group_sdp(_FLOWS, _SUB_IMAGE, division="PHASED")


def test_an_interlaced_group_is_not_written():
    with pytest.raises(ValueError, match="interlace"):
        format_group_sdp(_FLOWS, replace(_SUB_IMAGE, interlaced=True))


def test_a_sub_image_two_sample_interleave_cannot_make_is_not_written():
    with pytest.raises(ValueError, match="divide"):
        format_group_sdp(_FLOWS, replace(_SUB_IMAGE, width=3839))


def test_two_constituents_on_one_multicast_address_are_not_written():
    """RP 2110-23 section 5.6 binds the sender to a distinct multicast
    address each, whatever the ports."""
    flows = (*_FLOWS[:3], SdpFlow("239.10.0.1", 20002, _SENDER))
    with pytest.raises(ValueError, match=r"5\.6"):
        format_group_sdp(flows, _SUB_IMAGE)


def test_one_unicast_flow_written_twice_is_not_two_constituents():
    flows = tuple(SdpFlow(f"192.0.2.{n}", 5004) for n in (10, 11, 12, 10))
    with pytest.raises(ValueError, match="cannot tell"):
        format_group_sdp(flows, _SUB_IMAGE)


def test_every_constituent_is_validated_as_a_single_flow_offer_is():
    flows = (*_FLOWS[:3], SdpFlow("239.10.0.4", 20000))
    with pytest.raises(ValueError, match="any_source"):
        format_group_sdp(flows, _SUB_IMAGE)


# --- 4:2:0 under division ----------------------------------------------------
#
# RP 2110-23 section 5.2.3 splits by 2SI "as per SMPTE ST 425-5" and, for
# 4320 lines, "as described in SMPTE ST 2082-12". ST 425-5:2019 section 5.2.1
# deals even essence lines to sub-images 1 and 2 and odd ones to 3 and 4, and
# makes every sub-image of a 4:2:0 source 4:2:2; ST 2082-12:2019 section 4.1
# does the same at 4320 lines. So no 2SI constituent is 4:2:0. Square
# division keeps rows contiguous, so its sub-images stay 4:2:0, and each has
# to be whole row pairs (ST 2110-20 sections 6.1.5 and 6.2.2).

_420_SUB_IMAGE = replace(_SUB_IMAGE, sampling="YCbCr-4:2:0", width=1920, height=1080)


def _420_annex(division: str, height: int = 1080) -> str:
    return (
        _ANNEX_B.replace("sampling=YCbCr-4:2:2", "sampling=YCbCr-4:2:0")
        .replace("height=1080", f"height={height}")
        .replace("MULTI-2SI", division)
    )


def test_a_2si_group_of_420_constituents_is_refused_by_name():
    with pytest.raises(ValueError, match=r"MULTI-2SI.*4:2:0.*ST 425-5"):
        parse_group_sdp(_420_annex(MULTI_2SI))


def test_a_2si_group_of_420_constituents_is_not_written():
    with pytest.raises(ValueError, match=r"MULTI-2SI.*4:2:0.*ST 425-5"):
        format_group_sdp(_FLOWS, _420_SUB_IMAGE, division=MULTI_2SI)


def test_a_square_division_of_420_constituents_reads_as_whole_row_pairs():
    group = parse_group_sdp(_420_annex(MULTI_SD))
    assert group.video.sampling == "YCbCr-4:2:0"
    assert (group.essence_width, group.essence_height) == (3840, 2160)


def test_a_square_division_of_420_into_odd_height_sub_images_is_refused():
    """A 1920x2162 essence quartered gives 1081-row sub-images, each ending
    in half a row pair."""
    with pytest.raises(ValueError, match="1081"):
        parse_group_sdp(_420_annex(MULTI_SD, height=1081))
    with pytest.raises(ValueError, match="1081"):
        format_group_sdp(
            _FLOWS, replace(_420_SUB_IMAGE, height=1081), division=MULTI_SD
        )


def test_an_interlaced_420_constituent_is_refused_citing_the_sampling():
    text = _420_annex(MULTI_SD).replace(
        "SSN=ST2110-20:2017", "SSN=ST2110-20:2017; interlace"
    )
    with pytest.raises(ValueError, match=r"6\.2\.5"):
        parse_group_sdp(text)


# Boundaries a mutation run found untested.


def test_a_division_group_beside_a_dup_group_is_refused():
    text = _annex("MULTI-2SI", 4).replace(
        "a=group:MULTI-2SI", "a=group:DUP 1 2\na=group:MULTI-2SI"
    )
    with pytest.raises(ValueError, match="primary and a secondary"):
        parse_group_sdp(text)


def test_two_division_groups_are_refused():
    text = _annex("MULTI-2SI", 4).replace(
        "a=group:MULTI-2SI 1 2 3 4",
        "a=group:MULTI-2SI 1 2 3 4\na=group:MULTI-SD 1 2 3 4",
    )
    with pytest.raises(ValueError, match="primary and a secondary"):
        parse_group_sdp(text)


def test_constituents_agreeing_on_a_non_default_tcs_draw_no_warning():
    text = _annex("MULTI-2SI", 4).replace("TCS=SDR", "TCS=PQ")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SdpConformanceWarning)
        parse_group_sdp(text)


def test_a_group_offer_carries_the_sender_type_and_any_source_it_is_given():
    sourceless = tuple(SdpFlow(flow.destination_ip, 20000) for flow in _FLOWS)
    text = format_group_sdp(
        sourceless, _SUB_IMAGE, sender_type="2110TPW", any_source=True
    )
    assert text.count("TP=2110TPW") == len(_FLOWS)
    with pytest.raises(ValueError, match="names no sender"):
        format_group_sdp(sourceless, _SUB_IMAGE)


# RP 2110-23 section 5.3: "An SDP object for each RTP stream shall be
# constructed in accordance with the provisions of SMPTE ST 2110-10. In
# addition, an SDP object which describes all the constituent streams shall
# be constructed". constituent_sdps derives the first kind from the second.


def test_each_constituent_of_annex_b_is_a_single_flow_offer_of_its_own():
    group = parse_group_sdp(_ANNEX_B)
    documents = constituent_sdps(_ANNEX_B)
    assert len(documents) == 4
    for flow, document in zip(group.flows, documents, strict=True):
        assert parse_sdp(document) == flow
        assert parse_video_format(document) == group.video


def test_a_constituent_offer_carries_no_grouping():
    for document in constituent_sdps(_ANNEX_B):
        assert "a=group:" not in document
        assert "a=mid:" not in document
        assert document.count("m=video") == 1


def test_a_constituent_offer_keeps_the_session_and_its_own_block_verbatim():
    """Whatever the group's writer stated stays stated: the session's origin
    and name, and a block's clock attributes, which ST 2110-10 section 8
    requires of every stream description."""
    clock = "a=ts-refclk:localmac=00-11-22-33-44-55\na=mediaclk:direct=0\n"
    text = _ANNEX_B.replace("a=mid:", f"{clock}a=mid:")
    for document in constituent_sdps(text):
        lines = document.splitlines()
        assert lines[:3] == ["v=0", "o=- 0 0 IN IP4 10.200.8.2", "s=Video 1"]
        assert "a=ts-refclk:localmac=00-11-22-33-44-55" in lines
        assert "a=mediaclk:direct=0" in lines


def test_constituent_offers_come_back_in_group_order():
    blocks = [_annex_block(str(n), f"239.252.0.{n}") for n in (1, 2, 3, 4)]
    text = _ANNEX_HEADER + "a=group:MULTI-2SI 1 2 3 4\n" + "".join(blocks[::-1])
    assert [parse_sdp(d).destination_ip for d in constituent_sdps(text)] == [
        "239.252.0.1",
        "239.252.0.2",
        "239.252.0.3",
        "239.252.0.4",
    ]


def test_constituent_offers_end_each_record_with_crlf():
    for document in constituent_sdps(_ANNEX_B):
        assert document.endswith("\r\n")
        assert "\n" not in document.replace("\r\n", "")


def test_a_written_group_splits_into_the_flows_it_was_written_from():
    flows = [SdpFlow(f"239.100.0.{n}", 20000, "192.168.100.2") for n in range(1, 5)]
    video = SdpVideo(1920, 1080, Fraction(50), 10, "YCbCr-4:2:2", "BT709")
    documents = constituent_sdps(format_group_sdp(flows, video))
    assert [parse_sdp(document) for document in documents] == flows


def test_a_document_that_is_no_group_does_not_split():
    single = _annex_block("1", "239.252.0.0").replace("a=mid:1\n", "")
    with pytest.raises(ValueError, match="parse_sdp"):
        constituent_sdps(_ANNEX_HEADER + single)


# ST 2022-7 over a group, RP 2110-23 section 5.4: the division's group line
# duplicated, the primary constituents tagged 1P to NP and the secondary ones
# 1S to NS, and each constituent's two streams paired by an RFC 7104
# a=group:DUP line, the primary's tag first. Annex D is the reference.


def _redundant(
    semantics: str = MULTI_SD,
    *,
    primary_line: str = "",
    secondary_line: str = "",
    dup_lines: str = "",
) -> str:
    return (
        _ANNEX_HEADER
        + (primary_line or f"a=group:{semantics} 1P 2P 3P 4P\n")
        + (secondary_line or f"a=group:{semantics} 1S 2S 3S 4S\n")
        + (dup_lines or "".join(f"a=group:DUP {n}P {n}S\n" for n in range(1, 5)))
        + "".join(_annex_block(f"{n}P", f"239.252.0.{n - 1}") for n in range(1, 5))
        + "".join(_annex_block(f"{n}S", f"239.252.1.{n - 1}") for n in range(1, 5))
    )


def test_annex_d_reads_as_a_primary_and_a_secondary_square_division():
    primary, secondary = parse_redundant_group_sdp(_ANNEX_D)
    assert primary.division == secondary.division == MULTI_SD
    assert primary.flows == tuple(SdpFlow(f"239.252.0.{n}", 30000) for n in range(4))
    assert secondary.flows == tuple(SdpFlow(f"239.252.1.{n}", 30000) for n in range(4))
    assert primary.video == secondary.video
    assert (primary.essence_width, primary.essence_height) == (3840, 2160)


def test_the_primary_is_the_group_the_dup_lines_name_first():
    """Section 5.4: "<identifier_1> shall correspond to the primary group",
    whatever order the two group lines are written in."""
    text = _redundant(
        primary_line="a=group:MULTI-SD 1S 2S 3S 4S\n",
        secondary_line="a=group:MULTI-SD 1P 2P 3P 4P\n",
    )
    primary, _ = parse_redundant_group_sdp(text)
    assert primary.flows[0].destination_ip == "239.252.0.0"


def test_a_group_protecting_only_some_constituents_is_refused():
    """Section 5.4: "Either all of the constituent streams, or none of the
    streams shall be protected"."""
    dup = "".join(f"a=group:DUP {n}P {n}S\n" for n in range(1, 4))
    with pytest.raises(ValueError, match="all"):
        parse_redundant_group_sdp(_redundant(dup_lines=dup))


def test_a_dup_line_pairing_two_constituents_is_refused():
    """A pair of different sub-images protects neither."""
    dup = "a=group:DUP 1P 2S\na=group:DUP 2P 1S\na=group:DUP 3P 3S\na=group:DUP 4P 4S\n"
    with pytest.raises(ValueError, match="1P"):
        parse_redundant_group_sdp(_redundant(dup_lines=dup))


def test_a_dup_line_naming_both_streams_of_one_group_is_refused():
    dup = "a=group:DUP 1P 2P\n" + "".join(
        f"a=group:DUP {n}P {n}S\n" for n in range(2, 5)
    )
    with pytest.raises(ValueError, match="DUP"):
        parse_redundant_group_sdp(_redundant(dup_lines=dup))


def test_groups_of_two_divisions_are_refused():
    text = _redundant(secondary_line="a=group:MULTI-2SI 1S 2S 3S 4S\n")
    with pytest.raises(ValueError, match="MULTI-2SI"):
        parse_redundant_group_sdp(text)


def test_a_redundant_numbered_tag_out_of_its_position_is_refused():
    text = _redundant(primary_line="a=group:MULTI-SD 2P 1P 3P 4P\n").replace(
        "a=group:DUP 1P 1S\na=group:DUP 2P 2S\n",
        "a=group:DUP 2P 1S\na=group:DUP 1P 2S\n",
    )
    with pytest.raises(ValueError, match="position"):
        parse_redundant_group_sdp(text)


def test_a_secondary_of_another_format_is_refused():
    blocks = _ANNEX_D.split("m=video")
    blocks[5] = blocks[5].replace("depth=10", "depth=12")
    with pytest.raises(ValueError, match="depth"):
        parse_redundant_group_sdp("m=video".join(blocks))


def test_a_duplicate_of_another_time_offset_warns():
    """Section 5.4: "The primary and duplicate stream shall not have
    different time offsets"."""
    blocks = _ANNEX_D.split("m=video")
    blocks[5] = blocks[5].replace("SSN=ST2110-20:2017", "SSN=ST2110-20:2017; TROFF=40")
    with pytest.warns(SdpConformanceWarning, match="TROFF"):
        parse_redundant_group_sdp("m=video".join(blocks))


def test_a_redundant_pair_naming_one_path_twice_is_refused():
    text = _ANNEX_D.replace("239.252.1.2\n", "239.252.0.2\n")
    with pytest.raises(ValueError, match="one path"):
        parse_redundant_group_sdp(text)


def test_a_group_with_no_redundancy_is_read_by_the_group_parse():
    with pytest.raises(ValueError, match="parse_group_sdp"):
        parse_redundant_group_sdp(_ANNEX_B)


def test_a_redundant_temporal_division_is_refused_by_name():
    with pytest.raises(ValueError, match="PHASED"):
        parse_redundant_group_sdp(_redundant("PHASED"))


@pytest.mark.parametrize("parse", [parse_group_sdp, parse_dup_sdp, parse_sdp])
def test_the_other_parses_refuse_a_redundant_group_naming_its_parse(parse):
    with pytest.raises(ValueError, match="parse_redundant_group_sdp"):
        parse(_ANNEX_D)


# Writing.

_PAIRED_SUB_IMAGE = SdpVideo(
    1920, 1080, Fraction(60000, 1001), 10, "YCbCr-4:2:2", "BT709"
)
_PRIMARY_FLOWS = [SdpFlow(f"239.252.0.{n}", 30000, "10.200.8.2") for n in range(4)]
_SECONDARY_FLOWS = [SdpFlow(f"239.252.1.{n}", 30000, "10.200.9.2") for n in range(4)]


def test_an_emitted_redundant_group_is_the_document_section_5_4_describes():
    text = format_redundant_group_sdp(
        _PRIMARY_FLOWS, _SECONDARY_FLOWS, _PAIRED_SUB_IMAGE, division=MULTI_SD
    )
    lines = text.split("\r\n")
    assert "a=group:MULTI-SD 1P 2P 3P 4P" in lines
    assert "a=group:MULTI-SD 1S 2S 3S 4S" in lines
    assert [line for line in lines if line.startswith("a=group:DUP")] == [
        f"a=group:DUP {n}P {n}S" for n in range(1, 5)
    ]
    # Each section ends with its a=mid:, primaries first (Annex D).
    mids = [i for i, line in enumerate(lines) if line.startswith("a=mid:")]
    assert [lines[i] for i in mids] == [f"a=mid:{n}P" for n in range(1, 5)] + [
        f"a=mid:{n}S" for n in range(1, 5)
    ]
    for i in mids:
        assert lines[i + 1].startswith("m=video") or lines[i + 1] == ""


@pytest.mark.parametrize("division", [MULTI_2SI, MULTI_SD])
def test_an_emitted_redundant_group_parses_back(division):
    text = format_redundant_group_sdp(
        _PRIMARY_FLOWS, _SECONDARY_FLOWS, _PAIRED_SUB_IMAGE, division=division
    )
    primary, secondary = parse_redundant_group_sdp(text)
    assert list(primary.flows) == _PRIMARY_FLOWS
    assert list(secondary.flows) == _SECONDARY_FLOWS
    assert primary.video == secondary.video == _PAIRED_SUB_IMAGE
    assert primary.division == division


def test_groups_of_unequal_counts_are_not_written():
    with pytest.raises(ValueError, match="every constituent"):
        format_redundant_group_sdp(
            _PRIMARY_FLOWS, _SECONDARY_FLOWS[:3], _PAIRED_SUB_IMAGE
        )


def test_a_pair_on_one_path_is_not_written():
    secondary = [_PRIMARY_FLOWS[0], *_SECONDARY_FLOWS[1:]]
    with pytest.raises(ValueError, match="one path"):
        format_redundant_group_sdp(_PRIMARY_FLOWS, secondary, _PAIRED_SUB_IMAGE)


def test_a_secondary_group_sharing_a_multicast_address_is_not_written():
    secondary = [
        *_SECONDARY_FLOWS[:3],
        replace(
            _SECONDARY_FLOWS[3], destination_ip="239.252.1.0", destination_port=30002
        ),
    ]
    with pytest.raises(ValueError, match=r"5\.6"):
        format_redundant_group_sdp(_PRIMARY_FLOWS, secondary, _PAIRED_SUB_IMAGE)


def test_a_redundant_temporal_division_is_not_written():
    with pytest.raises(ValueError, match="PHASED"):
        format_redundant_group_sdp(
            _PRIMARY_FLOWS, _SECONDARY_FLOWS, _PAIRED_SUB_IMAGE, division="PHASED"
        )


@pytest.mark.parametrize("parse", [parse_group_sdp, parse_redundant_group_sdp])
def test_a_troff_warning_names_the_caller_of_either_group_parse(parse):
    text = _ANNEX_D if parse is parse_redundant_group_sdp else _ANNEX_B
    blocks = text.split("m=video")
    blocks[1] = blocks[1].replace("SSN=ST2110-20:2017", "SSN=ST2110-20:2017; TROFF=40")
    with pytest.warns(SdpConformanceWarning, match="TROFF") as record:
        parse("m=video".join(blocks))
    assert record[0].filename == __file__
