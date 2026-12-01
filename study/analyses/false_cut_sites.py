#!/usr/bin/env python3
"""Is the sequence at a skera false cut part of the cDNA? Four tests on the calibration set.

A false cut is a gap between two consecutive skera S-reads with none of our adapters within 5 bp (skera.false_cuts). The
bases of the gap are the ones skera removed as an adapter, and the S-read before the gap carries the letter skera gave
it. Every false cut that lies inside one molecule of ours, in a read skera passes, goes through four tests.

1. skera's own list. skera 1.2.0, run on the same HiFi reads, writes every adapter it found (found_adapters.csv.gz).
   Does the list hold an adapter at the cut, and with the letter of the delivered S-reads? Does it hold the real adapter
   of that letter, the one our segmentation finds at an end of the cut molecule?
2. Genome. The whole cut molecule, from our adapter on one side to our adapter on the other, is mapped to the reference
   with minimap2 -ax splice:hq. The cut is templated when one alignment covers the removed bases and FLANK bases on
   either side and at most MAX_MISMATCH removed base differs from the reference; an exon junction in that window is
   counted apart. Controls: one random window of CONTROL_LEN bp, at least CONTROL_MARGIN bp from either end, in each of
   as many proper molecules of CONTROL_MIN_MOLECULE bp or more, from passing reads without a false cut (seed 1).
3. Removed bases. How many bases skera removed, and the edits between them and the part of the adapter skera named that
   they match best (either strand).
4. Recurrence. The templated cuts are counted by genomic position, both strands together. For every position with at
   least MIN_CUTS cuts, the sequence of one read at the cut with SIG_FLANK bases on either side is searched, by exact
   match on both strands, in every HiFi read skera passes. Each copy is placed in the molecule of ours that holds it
   and classed by slot (the molecule after the real adapter of the site's letter in read direction, the molecule before
   it, or another slot), by whether the site reads in the same direction as the adapters of the read, and by whether
   skera cut there. With --gtf, each position gets the name of a gene with an exon there (a protein-coding gene first).

Inputs: a truth directory with read_summary, read_features, segments (the delivered S-reads) and annot_segments
parquets, the HiFi BAM of the same reads and skera 1.2.0's found_adapters.csv.gz for them.
Writes into --out: false_cut_sites_summary.json, false_cut_tests.tsv (the tests as counts), false_cut_genome_classes.tsv,
false_cut_removed_bases.tsv, false_cut_slot_cut_rate.tsv and false_cut_positions.tsv; and into --out/work the per-read
files (molecules.fa, molecules.sam, sites.tsv, copies.tsv), which hold read sequences and are not kept with the results.
--ref and --minimap2 default to reference_fasta and minimap2 of study/study.toml and study.local.toml.
Usage, from the repository root:
  study/analyses/false_cut_sites.py --truth <dir> --hifi <bam> --found-adapters <csv.gz> --out <dir>
      [--ref <genome fasta>] [--minimap2 PATH] [--gtf <annotation>] [--threads 4] [--processes 4]
"""
import argparse
import bisect
import gzip
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import edlib
import polars as pl
import pysam

from kinnex_qc.io import iter_bam
from kinnex_qc.patterns import MAS, MAS_ORDER, revcomp
from kinnex_qc.skera import false_cuts

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from config import load_config  # noqa: E402

FLANK = 10              # bp either side of the removed bases that the alignment must cover
MAX_MISMATCH = 1        # removed bases that may differ from the reference
CONTROL_LEN = 17        # bp of a control window, the length of an adapter
CONTROL_MARGIN = 100    # bp between a control window and either end of its molecule
CONTROL_MIN_MOLECULE = 300      # bp: the shortest molecule that gets a control window
END_TOL = 4             # bp: a real adapter sits at an end of the cut molecule when it ends or starts this close to it
FOUND_TOL = 3           # bp: a found_adapters entry lies at a cut or an adapter when it overlaps it widened by this much
MIN_CUTS = 10           # templated cuts at one genomic position for the position to be searched in every read
SIG_FLANK = 14          # bp either side of the removed bases in the sequence searched for
CUT_TOL = 3             # bp: a copy is cut when a false cut starts this close to it
SLOTS = ("molecule after the real adapter", "molecule before the real adapter", "another slot")
TEMPLATED = ("templated", "templated, exon junction in the window")
CLASSES = (*TEMPLATED, "covered, 2 or more bases differ from the reference", "alignment ends at the site",
           "site outside the alignment", "unmapped")


def local_edits(seq: str, letter: str) -> tuple[int, str]:
    """Edits between seq and the part of adapter `letter` it matches best, and the strand of that match ("+": the
    adapter as written)."""
    f = edlib.align(seq, MAS[letter], mode="HW", task="distance")["editDistance"]
    r = edlib.align(seq, revcomp(MAS[letter]), mode="HW", task="distance")["editDistance"]
    return (f, "+") if f <= r else (r, "-")


def cut_sites(sk: pl.DataFrame, feats: pl.DataFrame, mols: pl.DataFrame) -> pl.DataFrame:
    """One row per false cut inside one molecule of ours (kind false_cut) and as many control windows (kind control):
    zm, the molecule (start, end, left_token, right_token), the removed bases or the window (cut_start, cut_end, read
    coordinates) and the index of the letter skera gave the cut (letter_index; 3 for a control)."""
    fc = false_cuts(sk, feats)
    hit = (fc.join(mols, on="zm").filter((pl.col("start") <= pl.col("cut_start")) & (pl.col("cut_end") <= pl.col("end")))
           .with_columns(pl.col("dr_before").cast(pl.Int64).alias("letter_index"), pl.lit("false_cut").alias("kind")))
    pool = mols.filter((pl.col("end_class") == "proper") & ~pl.col("zm").is_in(fc["zm"].unique())
                       & (pl.col("end") - pl.col("start") >= CONTROL_MIN_MOLECULE))
    ctl = pool.sample(n=hit.height, seed=1)
    rnd = random.Random(1)
    starts = [rnd.randrange(s + CONTROL_MARGIN, e - CONTROL_MARGIN - CONTROL_LEN) for s, e in ctl.select("start", "end").iter_rows()]
    ctl = ctl.with_columns(pl.Series("cut_start", starts, dtype=pl.Int64)).with_columns(
        (pl.col("cut_start") + CONTROL_LEN).alias("cut_end"), pl.lit(3, dtype=pl.Int64).alias("letter_index"), pl.lit("control").alias("kind"))
    cols = ["zm", "start", "end", "left_token", "right_token", "cut_start", "cut_end", "letter_index", "kind"]
    return pl.concat([hit.select(cols), ctl.select(cols)]).with_row_index("id").with_columns(("m" + pl.col("id").cast(pl.Utf8)).alias("id"))


def found_adapter_test(cuts: pl.DataFrame, feats: pl.DataFrame, path: str) -> dict:
    """Test 1 on the false cuts `cuts` (cut_sites' rows of kind false_cut): what skera's found_adapters.csv.gz lists at
    the cuts and at the real adapters of the same letter at an end of the cut molecules."""
    want, rows = set(cuts["zm"].to_list()), []
    with gzip.open(path, "rt") as fh:
        next(fh)
        for line in fh:
            name, _, ai, s, e = line.rstrip("\n").split(",")
            zm = int(name.split("/")[1])
            if zm in want:
                rows.append((zm, int(ai), int(s), int(e)))
    found = pl.DataFrame(rows, schema={"zm": pl.Int64, "adapter_index": pl.Int64, "fs": pl.Int64, "fe": pl.Int64}, orient="row")
    c = cuts.select("id", pl.col("zm").cast(pl.Int64), "start", "end", "cut_start", "cut_end", "letter_index")
    at_cut = c.join(found, on="zm").filter((pl.col("fs") < pl.col("cut_end") + FOUND_TOL) & (pl.col("fe") > pl.col("cut_start") - FOUND_TOL))
    mas = (feats.filter(pl.col("kind") == "MAS")
           .select(pl.col("zm").cast(pl.Int64), pl.col("name").replace_strict({x: i for i, x in enumerate(MAS_ORDER)}, return_dtype=pl.Int64).alias("our_index"),
                   pl.col("start").cast(pl.Int64).alias("a_start"), pl.col("end").cast(pl.Int64).alias("a_end"), "edits"))
    real = (c.join(mas, on="zm")
            .filter((((pl.col("a_end") - pl.col("start")).abs() <= END_TOL) | ((pl.col("a_start") - pl.col("end")).abs() <= END_TOL))
                    & (pl.col("our_index") == pl.col("letter_index"))))
    listed = real.join(found, on="zm").filter((pl.col("fs") < pl.col("a_end") + FOUND_TOL) & (pl.col("fe") > pl.col("a_start") - FOUND_TOL))
    return {"false_cuts": c.height, "found_at_cut": at_cut["id"].n_unique(),
            "found_at_cut_same_letter": at_cut.filter(pl.col("adapter_index") == pl.col("letter_index"))["id"].n_unique(),
            "found_at_cut_same_coordinates": at_cut.filter((pl.col("fs") == pl.col("cut_start")) & (pl.col("fe") == pl.col("cut_end")))["id"].n_unique(),
            "real_adapters": real["id"].n_unique(), "real_adapters_exact": real.filter(pl.col("edits") == 0)["id"].n_unique(),
            "real_adapters_listed": listed["id"].n_unique()}


def window_alignment(pairs: list[tuple[int, int, str]], length: int, reverse: bool, cut_start: int, cut_end: int) -> dict:
    """What one alignment says about a cut: pairs are its aligned columns (query position, reference position, reference
    base; lowercase for a mismatch), length the query length, and the cut is given on the molecule as written to the
    FASTA. n_aligned: columns inside the window (the removed bases and FLANK either side); covered: every base of the
    window is aligned; matches: removed bases equal to the reference; max_ref_step: the largest step between
    neighbouring reference positions in the window (above 3: an intron); ref_pos: the lowest reference position under
    the removed bases, -1 when none is aligned."""
    lo, hi = cut_start - FLANK, cut_end + FLANK
    pos = {}
    for q, r, b in pairs:
        o = length - 1 - q if reverse else q
        if lo <= o < hi:
            pos[o] = (r, b)
    refs = sorted(r for r, _ in pos.values())
    under = [pos[o] for o in range(cut_start, cut_end) if o in pos]
    return {"n_aligned": len(pos), "covered": len(pos) == hi - lo, "cut_len": cut_end - cut_start,
            "matches": sum(1 for _, b in under if b.isupper()), "max_ref_step": max((b - a for a, b in zip(refs, refs[1:])), default=1),
            "ref_pos": min((r for r, _ in under), default=-1)}


def site_class(a: dict | None) -> str:
    """The class of a cut from its best alignment (window_alignment's result; None when the molecule is unmapped)."""
    if a is None:
        return "unmapped"
    if a["covered"] and a["matches"] >= a["cut_len"] - MAX_MISMATCH:
        return TEMPLATED[0] if a["max_ref_step"] <= 3 else TEMPLATED[1]
    if a["covered"]:
        return CLASSES[2]
    return CLASSES[4] if a["n_aligned"] == 0 else CLASSES[3]


def map_sites(sites: pl.DataFrame, seqs: dict[int, str], work: Path, ref: str, minimap2: str, threads: int) -> pl.DataFrame:
    """Test 2: sites with class, chrom and ref_pos, from the best alignment of each molecule (the one with most aligned
    columns in the window)."""
    with open(work / "molecules.fa", "w") as fa:
        for i, zm, s, e in sites.select("id", "zm", "start", "end").iter_rows():
            fa.write(f">{i}\n{seqs[zm][s:e]}\n")
    print("minimap2 " + subprocess.run([minimap2, "--version"], capture_output=True, text=True, check=True).stdout.strip(), file=sys.stderr)
    with open(work / "molecules.sam", "w") as fh:
        subprocess.run([minimap2, "-ax", "splice:hq", "--secondary=no", "-Y", "--MD", "-t", str(threads), ref, str(work / "molecules.fa")],
                       stdout=fh, check=True, stderr=subprocess.DEVNULL)
    where = {i: (c1 - s, c2 - s) for i, s, c1, c2 in sites.select("id", "start", "cut_start", "cut_end").iter_rows()}
    best = {}
    with pysam.AlignmentFile(str(work / "molecules.sam"), check_sq=False) as sam:
        for a in sam:
            if a.is_unmapped:
                continue
            rec = window_alignment(a.get_aligned_pairs(matches_only=True, with_seq=True), a.infer_read_length(), a.is_reverse, *where[a.query_name])
            if a.query_name not in best or rec["n_aligned"] > best[a.query_name]["n_aligned"]:
                best[a.query_name] = rec | {"chrom": a.reference_name}
    rows = [(i, site_class(best.get(i)), best.get(i, {}).get("chrom"), best.get(i, {}).get("ref_pos")) for i in sites["id"]]
    return sites.join(pl.DataFrame(rows, schema={"id": pl.Utf8, "class": pl.Utf8, "chrom": pl.Utf8, "ref_pos": pl.Int64}, orient="row"), on="id")


def removed_table(cuts: pl.DataFrame, seqs: dict[int, str]) -> pl.DataFrame:
    """Test 3: per false cut the bases skera removed, their number, and the edits and strand of their best match to the
    adapter skera named."""
    rows = []
    for i, zm, c1, c2, li in cuts.select("id", "zm", "cut_start", "cut_end", "letter_index").iter_rows():
        seq = seqs[zm][c1:c2]
        edits, strand = local_edits(seq, MAS_ORDER[li])
        rows.append((i, seq, len(seq), edits, strand))
    return pl.DataFrame(rows, schema={"id": pl.Utf8, "removed": pl.Utf8, "removed_len": pl.Int64, "edits": pl.Int64, "site_strand": pl.Utf8}, orient="row")


def slot_of(left: str | None, right: str | None, letter: str) -> str:
    """Where a molecule sits relative to the real adapter `letter`: left and right are the adapters at its two ends in
    read direction (a prime marks the reverse complement)."""
    if (left or "").rstrip("'") == letter:
        return SLOTS[0]
    return SLOTS[1] if (right or "").rstrip("'") == letter else SLOTS[2]


def scan(args: tuple[list[tuple[int, str]], list[tuple[str, str, str]]]) -> list[tuple[int, str, int]]:
    """(zm, position, read coordinate of the first removed base) of every exact copy of a signature or of its reverse
    complement in the reads."""
    reads, sigs = args
    hits = []
    for zm, seq in reads:
        for name, s, r in sigs:
            for pat in ((s, r) if s != r else (s,)):
                p = seq.find(pat)
                while p >= 0:
                    hits.append((zm, name, p + SIG_FLANK))
                    p = seq.find(pat, p + 1)
    return hits


def copies(tm: pl.DataFrame, cuts: pl.DataFrame, mols: pl.DataFrame, seqs: dict[int, str], processes: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Test 4: (positions, copies). positions: the genomic positions with at least MIN_CUTS templated cuts (tm), with
    the letter most of their cuts carry and the removed bases of one read. copies: every copy of their signatures in the
    reads seqs (zm, and start, the read coordinate of its first removed base), with slot, direction and whether skera cut
    it (a false cut of `cuts` starts within CUT_TOL bp)."""
    positions = (tm.group_by("chrom", "ref_pos").agg(pl.len().alias("false_cuts"), pl.col("id").first(), pl.col("letter_index").mode().first())
                 .filter(pl.col("false_cuts") >= MIN_CUTS).sort(["false_cuts", "chrom", "ref_pos"], descending=[True, False, False])
                 .with_columns((pl.col("chrom") + ":" + pl.col("ref_pos").cast(pl.Utf8)).alias("position"),
                               pl.col("letter_index").replace_strict(dict(enumerate(MAS_ORDER)), return_dtype=pl.Utf8).alias("letter")))
    rep = {r["id"]: r for r in tm.filter(pl.col("id").is_in(positions["id"])).iter_rows(named=True)}
    sigs, meta = [], {}
    for name, i, letter in positions.select("position", "id", "letter").iter_rows():
        r = rep[i]
        s = seqs[r["zm"]][r["cut_start"] - SIG_FLANK: r["cut_end"] + SIG_FLANK]
        sigs.append((name, s, revcomp(s)))
        meta[name] = (letter, r["cut_end"] - r["cut_start"], seqs[r["zm"]][r["cut_start"]:r["cut_end"]])
    items = list(seqs.items())
    chunks = [(items[i::4 * processes], sigs) for i in range(4 * processes)]
    with Pool(processes) as pool:
        hits = [h for part in pool.map(scan, chunks) for h in part]
    by_zm = defaultdict(list)
    for zm, s, e, lt, rt in mols.filter(pl.col("zm").is_in(list({h[0] for h in hits}))).select("zm", "start", "end", "left_token", "right_token").iter_rows():
        by_zm[zm].append((s, e, lt, rt))
    cut_at = defaultdict(list)
    for zm, c1 in cuts.select("zm", "cut_start").iter_rows():
        cut_at[zm].append(c1)
    rows = []
    for zm, name, p in hits:
        letter, n, _ = meta[name]
        m = next(((lt, rt) for s, e, lt, rt in by_zm.get(zm, []) if s <= p and p + n <= e), None)
        if m is None:
            rows.append((name, zm, p, "not inside one molecule", "", False))
            continue
        ascending = not (m[0] or m[1] or "").endswith("'")           # the read runs A to Q: its adapters appear as written
        same = (local_edits(seqs[zm][p:p + n], letter)[1] == "+") == ascending
        rows.append((name, zm, p, slot_of(*m, letter), "same direction as the adapters" if same else "opposite direction",
                     any(abs(c - p) <= CUT_TOL for c in cut_at.get(zm, []))))
    found = pl.DataFrame(rows, schema={"position": pl.Utf8, "zm": pl.Int64, "start": pl.Int64, "slot": pl.Utf8, "direction": pl.Utf8, "cut": pl.Boolean},
                         orient="row").sort("position", "zm", "start")
    positions = positions.with_columns(pl.col("position").replace_strict({k: v[2] for k, v in meta.items()}, return_dtype=pl.Utf8).alias("removed"))
    return positions.select("position", "chrom", "ref_pos", "letter", "false_cuts", "removed"), found


def gene_names(positions: pl.DataFrame, gtf: str) -> dict[str, str]:
    """position -> the name of a gene with an exon there, a protein-coding gene first, then the first in the file."""
    by_chrom = defaultdict(list)
    for name, chrom, pos in positions.select("position", "chrom", "ref_pos").iter_rows():
        by_chrom[chrom].append((pos + 1, name))                      # GTF coordinates are 1-based
    for v in by_chrom.values():
        v.sort()
    out, coding = {}, set()
    with (gzip.open(gtf, "rt") if str(gtf).endswith(".gz") else open(gtf)) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[2] != "exon" or f[0] not in by_chrom:
                continue
            v = by_chrom[f[0]]
            lo = bisect.bisect_left(v, (int(f[3]), ""))
            if lo == len(v) or v[lo][0] > int(f[4]):
                continue
            gene = f[8].split('gene_name "')[1].split('"')[0]
            is_coding = 'gene_type "protein_coding"' in f[8] or 'gene_biotype "protein_coding"' in f[8]
            for pos, name in v[lo:bisect.bisect_right(v, (int(f[4]), "~"))]:
                if name not in out or (is_coding and name not in coding):
                    out[name] = gene
                    if is_coding:
                        coding.add(name)
    return out


def tests_table(s: dict) -> pl.DataFrame:
    """The four tests as rows of counts: what is counted, how many, of how many."""
    rows = [
        ("1 skera's list: an adapter at the false cut", s["found_at_cut"], s["false_cuts"]),
        ("1 skera's list: that adapter has the letter of the delivered S-reads", s["found_at_cut_same_letter"], s["false_cuts"]),
        ("1 skera's list: the real adapter of that letter at an end of the cut molecule is listed", s["real_adapters_listed"], s["real_adapters"]),
        ("2 genome: the removed bases lie inside one alignment and match the reference", s["templated"], s["false_cuts"]),
        ("2 genome: the same for control windows", s["control_templated"], s["controls"]),
        (f"3 removed bases: {s['removed_bases_most_common']} bases, the most common number", s["removed_most_common"], s["false_cuts"]),
        ("3 removed bases: of those, one edit from a part of the named adapter", s["removed_most_common_one_edit"], s["removed_most_common"]),
        (f"4 recurrence: templated cuts at a position with at least {MIN_CUTS} cuts", s["false_cuts_at_positions"], s["templated"]),
        ("4 recurrence: copies cut, in the molecule after the real adapter", s["cut_after"], s["copies_after"]),
        ("4 recurrence: copies cut, in the molecule before the real adapter", s["cut_before"], s["copies_before"]),
        ("4 recurrence: copies cut, in another slot", s["cut_other"], s["copies_other"]),
    ]
    return pl.DataFrame(rows, schema={"test": pl.Utf8, "count": pl.Int64, "of": pl.Int64}, orient="row").with_columns((pl.col("count") / pl.col("of")).alias("share"))


def main(argv: list[str] | None = None) -> None:
    config = load_config(Path(__file__).resolve().parent.parent / "study.toml")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True, help="directory with read_summary, read_features, segments and annot_segments parquets")
    ap.add_argument("--hifi", required=True, help="HiFi BAM of the same reads")
    ap.add_argument("--found-adapters", required=True, help="found_adapters.csv.gz of skera 1.2.0 for the same reads")
    ap.add_argument("--ref", default=config.get("reference_fasta"), help="reference genome FASTA (default: reference_fasta of study/study.toml)")
    ap.add_argument("--minimap2", default=config.get("minimap2"), help="minimap2 executable (default: minimap2 of study/study.toml, else minimap2 on PATH)")
    ap.add_argument("--gtf", help="annotation GTF for the gene names of the positions (optional)")
    ap.add_argument("--threads", type=int, default=4, help="minimap2 threads")
    ap.add_argument("--processes", type=int, default=4, help="processes of the signature search")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)
    if not args.ref or args.ref.startswith("<"):
        ap.error("no reference genome: give --ref or set reference_fasta in study/study.local.toml")
    if not Path(args.ref).is_file():
        ap.error(f"reference genome not found: {args.ref}")
    t, out = Path(args.truth), Path(args.out)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)

    passing = (pl.read_parquet(t / "read_summary.parquet", columns=["zm", "source", "skera_passing"])
               .filter((pl.col("source") == "hifi") & pl.col("skera_passing"))["zm"])
    feats = pl.read_parquet(t / "read_features.parquet").filter((pl.col("source") == "hifi") & pl.col("zm").is_in(passing))
    sk = pl.read_parquet(t / "segments.parquet", columns=["zm", "di", "qs", "qe", "dl", "dr"]).filter(pl.col("zm").is_in(passing))
    mols = (pl.read_parquet(t / "annot_segments.parquet", columns=["zm", "source", "start", "end", "end_class", "left_token", "right_token"])
            .filter((pl.col("source") == "hifi") & pl.col("zm").is_in(passing)).drop("source").with_columns(pl.col("start", "end").cast(pl.Int64)))
    keep = set(passing.to_list())
    seqs = {r.get_tag("zm"): r.query_sequence for r in iter_bam(args.hifi, keep=keep.__contains__)}

    sites = cut_sites(sk, feats, mols)
    cuts = sites.filter(pl.col("kind") == "false_cut")
    summ = {"passing_reads": passing.len(), "false_cuts_in_passing_reads": false_cuts(sk, feats).height,
            "controls": sites.height - cuts.height} | found_adapter_test(cuts, feats, args.found_adapters)

    sites = map_sites(sites, seqs, work, args.ref, args.minimap2 or "minimap2", args.threads)
    sites = sites.join(removed_table(cuts, seqs), on="id", how="left")
    sites.write_csv(work / "sites.tsv", separator="\t")
    cuts = sites.filter(pl.col("kind") == "false_cut")
    by_class = {kind: Counter(sites.filter(pl.col("kind") == kind)["class"].to_list()) for kind in ("false_cut", "control")}
    tm = cuts.filter(pl.col("class").is_in(TEMPLATED))
    common = cuts.group_by("removed_len").len().sort(["len", "removed_len"], descending=[True, False])["removed_len"][0]
    summ |= {"templated": tm.height, "control_templated": sum(by_class["control"][c] for c in TEMPLATED),
             "removed_bases_most_common": common, "removed_most_common": cuts.filter(pl.col("removed_len") == common).height,
             "removed_most_common_one_edit": cuts.filter((pl.col("removed_len") == common) & (pl.col("edits") == 1)).height,
             "removed_adapter_length": cuts.filter(pl.col("removed_len") == CONTROL_LEN).height}

    per_position = tm.group_by("chrom", "ref_pos").len()
    positions, found = copies(tm, cuts, mols, seqs, args.processes)
    found.write_csv(work / "copies.tsv", separator="\t")
    labels = dict(zip(SLOTS, ("after", "before", "other")))
    by_slot = [e for k, label in labels.items() for e in ((pl.col("slot") == k).sum().alias(f"copies_{label}"),
                                                          ((pl.col("slot") == k) & pl.col("cut")).sum().alias(f"cut_{label}"))]
    summ |= {"positions": per_position.height, "false_cuts_at_positions_cut_twice_or_more": int(per_position.filter(pl.col("len") >= 2)["len"].sum()),
             "positions_searched": positions.height, "false_cuts_at_positions": int(positions["false_cuts"].sum()),
             "letters_of_positions": dict(sorted(Counter(positions["letter"].to_list()).items())), "copies": found.height}
    summ |= {k: int(v) for k, v in found.select(by_slot).row(0, named=True).items()}
    summ |= {"found_at_cut_share": summ["found_at_cut"] / summ["false_cuts"], "templated_share": summ["templated"] / summ["false_cuts"],
             "control_templated_share": summ["control_templated"] / summ["controls"], "removed_most_common_share": summ["removed_most_common"] / summ["false_cuts"],
             "removed_most_common_one_edit_share": summ["removed_most_common_one_edit"] / summ["removed_most_common"],
             "false_cuts_at_positions_share": summ["false_cuts_at_positions"] / summ["templated"],
             **{f"cut_{x}_share": summ[f"cut_{x}"] / summ[f"copies_{x}"] for x in labels.values()}}
    positions = positions.join(found.group_by("position").agg(by_slot), on="position", how="left").fill_null(0)
    if args.gtf:
        genes = gene_names(positions, args.gtf)
        positions = positions.with_columns(pl.col("position").replace_strict(genes, default="", return_dtype=pl.Utf8).alias("gene"))
    positions.write_csv(out / "false_cut_positions.tsv", separator="\t")
    (pl.DataFrame([(c, by_class["false_cut"][c], by_class["control"][c]) for c in CLASSES],
                  schema={"class": pl.Utf8, "false_cuts": pl.Int64, "controls": pl.Int64}, orient="row")
     .write_csv(out / "false_cut_genome_classes.tsv", separator="\t"))
    (cuts.group_by("removed_len", "edits").len().rename({"removed_len": "removed_bases", "edits": "edits_to_named_adapter", "len": "false_cuts"})
     .sort("removed_bases", "edits_to_named_adapter").write_csv(out / "false_cut_removed_bases.tsv", separator="\t"))
    (found.group_by("slot", "direction").agg(pl.len().alias("copies"), pl.col("cut").sum())
     .with_columns((pl.col("cut") / pl.col("copies")).alias("share_cut")).sort("slot", "direction")
     .write_csv(out / "false_cut_slot_cut_rate.tsv", separator="\t"))
    tests_table(summ).write_csv(out / "false_cut_tests.tsv", separator="\t")
    (out / "false_cut_sites_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
