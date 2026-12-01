"""Tests for examples/make_false_cut_examples.py: which positions it shows, and the tracked FASTA and page. The real test
that regenerates them from the calibration set is part of tests/test_false_cut_sites.py, which runs the analysis they
are built from."""
import re
import sys

import polars as pl

from pipeline_helpers import REPO
from test_render import banned_hits

EXAMPLES = REPO / "examples"
sys.path.insert(0, str(EXAMPLES))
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


def test_tracked_example_files_are_plain_text():
    for p in (EXAMPLES / "make_false_cut_examples.py", EXAMPLES / "false_cut_sites.fasta", EXAMPLES / "false_cut_sites.html"):
        text = p.read_text()
        assert "—" not in text and "–" not in text, p.name
        assert not re.search(r"(?:^|[\s\"'=(])/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text), p.name
        assert banned_hits(text) == [], p.name
    page = (EXAMPLES / "false_cut_sites.html").read_text()
    assert page.count("<h2>") == 8 and page.count('class="false"') >= 4
