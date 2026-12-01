"""Tests for study/analyses/false_cut_sites.py: the four tests of whether a false cut lies in transcript sequence, on
hand-built inputs, and the tables of the calibration set against the tracked copies in docs/false_cut_sites."""
import gzip

import polars as pl
import pytest

from kinnex_qc.patterns import MAS, revcomp
from pipeline_helpers import REPO, run_analysis, run_script
from synth import complete_with_false_cut, frames

import false_cut_sites as fcs

TRACKED = REPO / "docs" / "false_cut_sites"


def test_local_edits_matches_a_part_of_the_adapter_on_either_strand():
    part = MAS["C"][:13]
    one_off = part[:1] + ("T" if part[1] != "T" else "A") + part[2:]
    assert fcs.local_edits(part, "C") == (0, "+")
    assert fcs.local_edits(one_off, "C") == (1, "+")
    assert fcs.local_edits(revcomp(one_off), "C") == (1, "-")
    assert fcs.local_edits(MAS["Q"], "Q") == (0, "+")           # Q is 14 bases, shorter than the other adapters


def _pairs(query_from: int, ref_from: int, n: int, mismatches=(), jump_at: int | None = None, jump: int = 500):
    """Aligned columns of n bases: query position, reference position, reference base (lowercase at a mismatch)."""
    out, r = [], ref_from
    for i in range(n):
        if jump_at is not None and query_from + i == jump_at:
            r += jump
        out.append((query_from + i, r, "a" if query_from + i in mismatches else "A"))
        r += 1
    return out


def test_site_class_of_each_kind_of_alignment():
    cut = (100, 113)                                             # 13 removed bases, window 90 to 123
    assert fcs.site_class(fcs.window_alignment(_pairs(0, 5000, 300), 300, False, *cut)) == "templated"
    assert fcs.site_class(fcs.window_alignment(_pairs(0, 5000, 300, mismatches={105}), 300, False, *cut)) == "templated"
    assert fcs.site_class(fcs.window_alignment(_pairs(0, 5000, 300, jump_at=118), 300, False, *cut)) == "templated, exon junction in the window"
    assert fcs.site_class(fcs.window_alignment(_pairs(0, 5000, 300, mismatches={105, 106}), 300, False, *cut)) \
        == "covered, 2 or more bases differ from the reference"
    assert fcs.site_class(fcs.window_alignment(_pairs(0, 5000, 110), 300, False, *cut)) == "alignment ends at the site"
    assert fcs.site_class(fcs.window_alignment(_pairs(150, 5000, 100), 300, False, *cut)) == "site outside the alignment"
    assert fcs.site_class(None) == "unmapped"


def test_window_alignment_turns_a_reverse_alignment_back_to_the_molecule():
    """On a reverse alignment pysam counts query positions on the reverse complement: position q is base length - 1 - q
    of the molecule as written."""
    a = fcs.window_alignment(_pairs(0, 7000, 300), 300, True, 100, 113)
    assert (a["covered"], a["matches"], a["cut_len"]) == (True, 13, 13)
    assert a["ref_pos"] == 7000 + 300 - 113                      # the lowest reference position under the removed bases
    assert fcs.window_alignment(_pairs(0, 7000, 300), 300, False, 100, 113)["ref_pos"] == 7100


def test_slot_of_reads_the_adapters_in_read_direction():
    assert fcs.slot_of("D", "E", "D") == "molecule after the real adapter"
    assert fcs.slot_of("C", "D", "D") == "molecule before the real adapter"
    assert fcs.slot_of("E'", "D'", "D") == "molecule before the real adapter"
    assert fcs.slot_of("D'", "C'", "D") == "molecule after the real adapter"
    assert fcs.slot_of("F", "G", "D") == "another slot"
    assert fcs.slot_of(None, "A", "D") == "another slot"


def test_scan_finds_a_signature_on_both_strands():
    sig = "ACGTTGCAAGGCTTAACCGGTTAACCGGAT" + "GATTACAGATTAC" + "CCATGGTTAACCAAGGTTCC"
    reads = [(1, "T" * 50 + sig + "T" * 50), (2, "G" * 20 + revcomp(sig) + "G" * 30 + sig), (3, "C" * 200)]
    hits = fcs.scan((reads, [("chr1:10", sig, revcomp(sig))]))
    assert sorted(hits) == [(1, "chr1:10", 50 + fcs.SIG_FLANK), (2, "chr1:10", 20 + fcs.SIG_FLANK),
                            (2, "chr1:10", 20 + len(sig) + 30 + fcs.SIG_FLANK)]


def _cut_inputs():
    """The read of synth.complete_with_false_cut (skera skips D at 1017-1034 and cuts at 1500-1514 inside the D to E
    molecule) and nine reads with one proper molecule each and no cut, for the controls."""
    reads = complete_with_false_cut()
    for zm in range(2, 11):
        reads[zm] = {"adapters": [("A", "+", 0, 17, 0), ("B", "+", 1017, 1034, 0)], "molecules": [(17, 1017, "proper", False, "A", "B")],
                     "sreads": [(17, 1017, 0, 1)]}
    feats, mols, sreads = frames(reads)
    return feats, mols.with_columns(pl.col("start", "end").cast(pl.Int64)), sreads


def test_cut_sites_gives_each_false_cut_its_molecule_and_a_control():
    feats, mols, sreads = _cut_inputs()
    sites = fcs.cut_sites(sreads, feats, mols)
    cut, control = sites.filter(pl.col("kind") == "false_cut"), sites.filter(pl.col("kind") == "control")
    assert cut.select("zm", "start", "end", "left_token", "cut_start", "cut_end", "letter_index").rows() == [(1, 1034, 2034, "D", 1500, 1514, 3)]
    assert control.height == 1 and control["zm"][0] != 1
    s, e, c1, c2 = control.select("start", "end", "cut_start", "cut_end").row(0)
    assert c2 - c1 == fcs.CONTROL_LEN and s + fcs.CONTROL_MARGIN <= c1 and c2 <= e - fcs.CONTROL_MARGIN
    assert sites["id"].to_list() == ["m0", "m1"]


def test_found_adapter_test_counts_the_list_at_the_cut_and_at_the_real_adapter(tmp_path):
    """skera's list holds an adapter D at the cut of read 1 and adapters C and E at its ends, but not the real D at
    1017-1034, which our segmentation finds at the start of the cut molecule."""
    feats, mols, sreads = _cut_inputs()
    cuts = fcs.cut_sites(sreads, feats, mols).filter(pl.col("kind") == "false_cut")
    path = tmp_path / "found_adapters.csv.gz"
    with gzip.open(path, "wt") as fh:
        fh.write("name,found_index,adapter_index,start,end\nmovie/1/ccs,0,2,0,17\nmovie/1/ccs,1,3,1500,1514\nmovie/1/ccs,2,4,2034,2051\n"
                 "movie/2/ccs,0,0,0,17\n")
    assert fcs.found_adapter_test(cuts, feats, str(path)) == {
        "false_cuts": 1, "found_at_cut": 1, "found_at_cut_same_letter": 1, "found_at_cut_same_coordinates": 1, "real_adapters": 1,
        "real_adapters_exact": 1, "real_adapters_listed": 0}
    with gzip.open(path, "wt") as fh:
        fh.write("name,found_index,adapter_index,start,end\nmovie/1/ccs,0,3,1017,1034\nmovie/1/ccs,1,4,1502,1516\n")
    assert fcs.found_adapter_test(cuts, feats, str(path)) == {
        "false_cuts": 1, "found_at_cut": 1, "found_at_cut_same_letter": 0, "found_at_cut_same_coordinates": 0, "real_adapters": 1,
        "real_adapters_exact": 1, "real_adapters_listed": 1}


def test_gene_names_prefers_a_protein_coding_gene_with_an_exon_at_the_position(tmp_path):
    def line(chrom, feature, start, end, gene, kind):
        return f'{chrom}\tsrc\t{feature}\t{start}\t{end}\t.\t+\t.\tgene_id "x"; gene_type "{kind}"; gene_name "{gene}";\n'

    gtf = tmp_path / "a.gtf"
    gtf.write_text("#comment\n" + line("chr1", "gene", 1, 5000, "BODY", "protein_coding") + line("chr1", "exon", 90, 120, "LNC1", "lncRNA")
                   + line("chr1", "exon", 100, 200, "PC1", "protein_coding") + line("chr1", "exon", 100, 200, "PC2", "protein_coding")
                   + line("chr2", "exon", 10, 20, "OTHER", "protein_coding") + line("chr3", "exon", 300, 400, "LNC3", "lncRNA"))
    positions = pl.DataFrame({"position": ["chr1:99", "chr1:500", "chr3:350"], "chrom": ["chr1", "chr1", "chr3"], "ref_pos": [99, 500, 350]})
    # ref_pos counts from 0, the GTF from 1: chr1:99 is base 100, inside LNC1 and PC1; chr1:500 lies in no exon
    assert fcs.gene_names(positions, str(gtf)) == {"chr1:99": "PC1", "chr3:350": "LNC3"}


def test_tests_table_gives_each_count_with_its_base():
    s = {"false_cuts": 100, "found_at_cut": 100, "found_at_cut_same_letter": 99, "real_adapters": 90, "real_adapters_listed": 0, "templated": 95,
         "controls": 100, "control_templated": 92, "removed_bases_most_common": 13, "removed_most_common": 60, "removed_most_common_one_edit": 59,
         "false_cuts_at_positions": 70,
         "cut_after": 49, "copies_after": 50, "cut_before": 1, "copies_before": 40, "cut_other": 0, "copies_other": 400}
    t = fcs.tests_table(s)
    assert t.columns == ["test", "count", "of", "share"] and t.height == 11
    assert t.filter(pl.col("test").str.contains("after the real adapter")).select("count", "of", "share").row(0) == (49, 50, 0.98)
    assert t.filter(pl.col("test").str.contains("control windows")).select("count", "of").row(0) == (92, 100)
    assert t.filter(pl.col("test") == "3 removed bases: 13 bases, the most common number").select("count", "of").row(0) == (60, 100)
    assert t.filter(pl.col("test").str.contains("of those, one edit")).select("count", "of").row(0) == (59, 60)


def test_tracked_tables_are_the_ones_the_script_names():
    assert sorted(p.name for p in TRACKED.iterdir()) == [
        "false_cut_genome_classes.tsv", "false_cut_positions.tsv", "false_cut_removed_bases.tsv", "false_cut_sites_summary.json",
        "false_cut_slot_cut_rate.tsv", "false_cut_tests.tsv"]
    tests = pl.read_csv(TRACKED / "false_cut_tests.tsv", separator="\t")
    assert tests.filter(pl.col("count") > pl.col("of")).height == 0


@pytest.mark.real
@pytest.mark.slow
def test_calibration_set_equals_the_tracked_tables(local, tmp_path):
    """The annotation is the one named in docs/data.md; without annotation_gtf in the local TOML the gene column is
    left out of the comparison and the examples, which are named by gene, are not rebuilt."""
    cal = local["calibration_dir"]
    gtf = ["--gtf", str(local["annotation_gtf"])] if "annotation_gtf" in local else []
    run_analysis("false_cut_sites.py", "--truth", str(cal / "nd_first200k_truth"), "--hifi", str(cal / "nd_first200k.hifi.nomod.bam"),
                 "--found-adapters", str(cal / "nd_first200k.skera120.found_adapters.csv.gz"), "--ref", str(local["reference_fasta"]),
                 "--minimap2", str(local["minimap2"]), "--threads", "16", "--processes", "16", *gtf, "--out", str(tmp_path / "out"))
    for p in sorted(TRACKED.iterdir()):
        new = tmp_path / "out" / p.name
        if p.name == "false_cut_positions.tsv" and not gtf:
            assert pl.read_csv(new, separator="\t").equals(pl.read_csv(p, separator="\t").drop("gene")), p.name
        else:
            assert new.read_bytes() == p.read_bytes(), p.name
    if gtf:                                                      # the examples are named by gene
        run_script(REPO / "examples" / "make_false_cut_examples.py", "--sites-dir", str(tmp_path / "out"), "--calibration-dir", str(cal),
                   "--out", str(tmp_path / "examples"))
        tracked = sorted(p.name for p in (REPO / "examples").glob("false_cut_sites*"))
        assert sorted(p.name for p in (tmp_path / "examples").iterdir()) == tracked
        for name in tracked:
            assert (tmp_path / "examples" / name).read_bytes() == (REPO / "examples" / name).read_bytes(), name
