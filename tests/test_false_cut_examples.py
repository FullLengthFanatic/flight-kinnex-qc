"""Tests for examples/make_false_cut_examples.py: which positions it shows, the tracked FASTA, page and drawings, and how
docs/build_docs.py shows them in docs/skera_cutting_error.md. The real test that regenerates them from the calibration
set is part of tests/test_false_cut_sites.py, which runs the analysis they are built from."""
import re
import sys
import xml.etree.ElementTree as ET

import polars as pl

from pipeline_helpers import REPO
from test_render import banned_hits

EXAMPLES = REPO / "examples"
sys.path.insert(0, str(EXAMPLES))
sys.path.insert(0, str(REPO / "docs"))
import build_docs  # noqa: E402
import make_false_cut_examples as mfe  # noqa: E402

KINDS = ["cut", "cut_chimera", "cut_fragment", "not_cut"]


def records() -> dict[str, tuple[str, str]]:
    """name -> (header, sequence) of the tracked FASTA."""
    out = {}
    for block in (EXAMPLES / "false_cut_sites.fasta").read_text().split(">")[1:]:
        header, *lines = block.splitlines()
        out[header.split()[0]] = (header, "".join(lines))
    return out


def test_pick_positions_takes_the_most_cut_position_of_the_two_commonest_letters():
    positions = pl.DataFrame({"position": ["chr1:5", "chr2:7", "chr3:9", "chr4:1", "chr5:2"], "letter": ["D", "C", "D", "F", "C"],
                              "false_cuts": [50, 90, 40, 300, 20]})
    assert [(r["position"], r["letter"]) for r in mfe.pick_positions(positions)] == [("chr2:7", "C"), ("chr1:5", "D")]


def test_tracked_fasta_holds_four_records_for_each_of_two_positions():
    recs = records()
    names = sorted({n.rsplit("_cut", 1)[0].removesuffix("_not") for n in recs})
    assert len(names) == 2 and list(recs) == [f"{n}_{k}" for n in dict.fromkeys(x.split("_")[0] for x in recs) for k in KINDS]
    positions = pl.read_csv(REPO / "docs" / "false_cut_sites" / "false_cut_positions.tsv", separator="\t")
    for name in names:
        row = positions.filter(pl.col("gene") == name).row(0, named=True)
        header, cut = recs[f"{name}_cut"]
        assert f"transcript position {row['position']}" in header and "BD144_ND" in header
        start, end = (int(x) for x in re.search(r"removed (\d+)-(\d+)", header).groups())
        removed = cut[start - 1:end]
        # the bases skera removes are uppercase, as are the three adapters, and nothing else
        assert removed.isupper() and len(removed) == len(row["removed"])
        assert sorted(len(m) for m in re.findall(r"[ACGT]+", cut)) == sorted([17, 17, 17, len(removed)])
        chimera, fragment, whole = (recs[f"{name}_{k}"][1] for k in KINDS[1:])
        assert chimera.lower() in cut.lower() and fragment.lower() in cut.lower()
        assert cut.lower().index(chimera.lower()) < cut.lower().index(fragment.lower())
        # the chimera holds the real adapter, the fragment none
        assert len(re.findall(r"[ACGT]{14,}", chimera)) == 1 and re.findall(r"[ACGT]{14,}", fragment) == []
        # the uncut read holds the same bases, marked, between two adapters
        assert removed in whole and sorted(len(m) for m in re.findall(r"[ACGT]+", whole)) == sorted([17, 17, len(removed)])


def test_each_position_has_a_drawing_with_both_reads_and_the_removed_bases():
    recs = records()
    names = list(dict.fromkeys(n.split("_")[0] for n in recs))
    assert sorted(p.name for p in EXAMPLES.glob("false_cut_sites_*.svg")) == sorted(f"false_cut_sites_{n}.svg" for n in names)
    for name in names:
        header = recs[f"{name}_cut"][0]
        removed = re.search(r"removes ([ACGT]+) ", header).group(1)
        svg = (EXAMPLES / f"false_cut_sites_{name}.svg").read_text()
        root = ET.fromstring(svg)                                # well-formed
        assert root.tag.endswith("svg") and root.attrib["viewBox"].split()[2] == str(mfe.WIDTH)
        text = " ".join(t.text or "" for t in root.iter("{http://www.w3.org/2000/svg}text"))
        zms = re.findall(r"zm=(\d+)", header + recs[f"{name}_not_cut"][0])
        assert all(f"Read {z}" in text for z in zms) and text.count(removed) == 3     # the heading line, the cut and the uncut copy
        assert "a chimera" in text and "a fragment" in text and "the whole molecule" in text
        # nothing is drawn or written outside the canvas
        assert all(0 <= float(e.attrib["x"]) <= mfe.WIDTH for e in root.iter() if "x" in e.attrib)


def test_alignment_sets_the_removed_bases_under_the_part_of_the_adapter_they_match():
    lines = build_docs.alignment("CCGGAGGAGGAGG", "ATTCTGGAGGAGGAGGT", "adapter D, reverse complement").splitlines()
    width = len("adapter D, reverse complement") + 2
    assert lines[0] == "bases skera removes".ljust(width) + "   CCGGAGGAGGAGG"
    assert lines[1] == " " * (width + 3) + "| |||||||||||"
    assert lines[2] == "adapter D, reverse complement".ljust(width) + "ATTCTGGAGGAGGAGGT"


def test_the_skera_page_shows_each_position_as_drawing_and_fasta_lines():
    page = (REPO / "docs" / "skera_cutting_error.md").read_text()
    block = build_docs.site_examples()
    assert block in page
    recs = records()
    for name in dict.fromkeys(n.split("_")[0] for n in recs):
        assert f"](../examples/false_cut_sites_{name}.svg)" in block and (EXAMPLES / f"false_cut_sites_{name}.svg").is_file()
        removed = re.search(r"removes ([ACGT]+) ", recs[f"{name}_cut"][0]).group(1)
        part = block.split(f"**{name}, ")[1].split("\n**")[0]
        shown = [x for x in part.splitlines() if re.fullmatch(r" *\d+ [ACGTacgt]+", x)]
        assert sum(removed in x for x in shown) == 2             # in the cut read and in the uncut one
        assert part.count("^" * len(removed) + " removed ") == 1 and part.count("^" * len(removed) + " same_bases ") == 1
        # every shown line is a line of the FASTA
        fasta = (EXAMPLES / "false_cut_sites.fasta").read_text().splitlines()
        assert all(x.split()[1] in fasta for x in shown)


def test_tracked_example_files_are_plain_text():
    for p in (EXAMPLES / "make_false_cut_examples.py", EXAMPLES / "false_cut_sites.fasta", EXAMPLES / "false_cut_sites.html",
              *sorted(EXAMPLES.glob("false_cut_sites_*.svg"))):
        text = p.read_text()
        assert "—" not in text and "–" not in text, p.name
        assert not re.search(r"(?:^|[\s\"'=(])/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text), p.name
        assert banned_hits(text) == [], p.name
    page = (EXAMPLES / "false_cut_sites.html").read_text()
    assert page.count("<h2>") == 8 and page.count('class="false"') >= 4
