#!/usr/bin/env python3
"""What skera writes when it cuts at a look-alike sequence: real reads of BD144_ND, as a FASTA file, a colour view and
one drawing per position (false_cut_sites.fasta, false_cut_sites.html and false_cut_sites_<name>.svg, in --out).

For two transcript positions that skera cuts again and again (the position with most false cuts among those skera
labels with the commonest letter, and the same for the second commonest letter; study/analyses/false_cut_sites.py),
four records each:
  <name>_cut             the stretch of a read from the adapter before the real adapter to the adapter after the cut
                         molecule: two molecules, and between them the real adapter that skera does not cut at
  <name>_cut_chimera     the first S-read skera writes from that stretch: the whole first molecule, the real adapter
                         and the start of the second molecule
  <name>_cut_fragment    the second S-read: the rest of the second molecule
  <name>_not_cut         a read in which the same transcript sequence sits in another slot of the array: skera does
                         not cut there and writes the molecule whole
<name> is the gene at the position when the positions table has gene names, else chromosome_position.
A transcript reads in one direction in every read that runs A to Q, so the bases skera removes match the adapter as
written at some positions and its reverse complement at others. The cut read is the one with the lowest ZMW number
among reads that run A to Q, have one false cut, and hold the cut
molecule and the molecule before it as proper molecules of 400 to 2,500 bp with the real adapter between them matched
exactly. The uncut read is the one with the lowest ZMW number among reads that run A to Q, have no false cut, and hold
the sequence in a proper molecule of another slot that one S-read covers from adapter to adapter.
In the FASTA, UPPERCASE marks the adapters and the bases skera removes (in the uncut read: the same bases, kept). TSO
and Read1 are listed in the header. Header coordinates are 1-based, inclusive, on the shown sequence.
The drawing shows both reads to one scale, with the S-reads skera writes under each, and the sequence at the real
adapter, at the cut and at the uncut copy; docs/skera_cutting_error.md shows it.
Usage: examples/make_false_cut_examples.py --sites-dir DIR [--calibration-dir DIR] [--out DIR]
--sites-dir is the output folder of study/analyses/false_cut_sites.py (its work/ folder holds the per-read tables);
--calibration-dir defaults to calibration_dir of study/study.toml and study.local.toml; --out defaults to this folder.
"""
import argparse
import sys
from html import escape
from pathlib import Path

import polars as pl

from kinnex_qc.io import iter_bam
from kinnex_qc.patterns import MAS, MAS_ORDER, revcomp
from kinnex_qc.viewer import CSS, LABEL, html_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study" / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study" / "analyses"))
from config import load_config  # noqa: E402
from false_cut_sites import SLOTS, TEMPLATED, local_edits  # noqa: E402

WRAP = 100
SAMPLE = "BD144_ND"
MOLECULE_BP = (400, 2500)
EDGE = 5                # bp: an S-read ends at an adapter or a cut when its end is this close
PAGE_LABEL = {**LABEL, "false": "bases skera removes as an adapter at this transcript position"}

HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>skera false cuts at transcript sequence</title><style>
body{font:15px/1.5 Helvetica,Arial,sans-serif;color:#1B1F24;background:#FFFFFF;margin:0;padding:24px 20px 60px}
main{max-width:1100px;margin:0 auto} h1{font-size:24px;margin:0 0 6px} h2{font-size:18px;margin:36px 0 6px}
p,li{max-width:95ch} ul{padding-left:20px;margin:4px 0 10px} .note{color:#5B636E;font-size:14px}
""" + CSS + """
</style></head><body><main>
<h1>What skera writes when it cuts at a look-alike sequence</h1>
<p class="note">HiFi reads from the BD144 ND library, from the first 200,000 reads of the cell. For each of two transcript positions: a read in which
skera cuts there, the two S-reads it writes from that read, and a read in which the same sequence sits in another slot and is left whole.
Positions are 1-based on the shown sequence; hover over a coloured stretch for its name and coordinates. The same records are in false_cut_sites.fasta.</p>
<p class="key"><span class="adapter">adapter</span><span class="tso">TSO</span><span class="r1">Read1</span><span class="false">bases skera removes</span>
<span style="padding:0">lowercase: cDNA</span></p>"""
INK, MUTED, FILL = "#1B1F24", "#5B636E", {"adapter": "#1B1F24", "tso": "#9CC3E6", "r1": "#F4D2DF", "false": "#F6C445", "molecule": "#DDE2E7"}
WIDTH, MARGIN, CHAR, SEQ_FLANK = 980, 20, 7.4, 40
TITLE = {"cut": "skera cuts inside the second molecule", "cut_chimera": "First S-read: a chimera", "cut_fragment": "Second S-read: a fragment",
         "not_cut": "The same sequence in another slot: not cut"}


def kind(name: str) -> str:
    return {"TSO": "tso", "R1": "r1", "removed": "false", "same_bases": "false"}.get(name.rstrip("'"), "adapter")


def text(x: float, y: float, s: str, size: int = 12, fill: str = INK, weight: str = "normal", anchor: str = "start") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(s)}</text>')


def track(y: float, lo: int, scale: float, marks: list[tuple[str, int, int, str]], molecules: list[tuple[int, int]],
          sreads: list[tuple[int, int, str]], site: tuple[int, int, str]) -> list[str]:
    """One stretch of a read drawn to scale: molecules as grey bars, Read1 and TSO at their ends, adapters as black blocks
    with their names above, the site as a yellow block with its label, and under them the S-reads skera writes."""
    def x(pos: int) -> float:
        return MARGIN + (pos - lo) * scale

    out = [f'<rect x="{x(a):.1f}" y="{y}" width="{(b - a) * scale:.1f}" height="14" fill="{FILL["molecule"]}"/>' for a, b in molecules]
    for name, a, b, k in marks:
        if k in ("tso", "r1"):
            out.append(f'<rect x="{x(a):.1f}" y="{y}" width="{max((b - a) * scale, 3):.1f}" height="14" fill="{FILL[k]}"/>')
    for name, a, b, k in marks:
        if k == "adapter":
            mid = (x(a) + x(b)) / 2
            out += [f'<rect x="{mid - 2.5:.1f}" y="{y - 3}" width="5" height="20" fill="{FILL["adapter"]}"/>', text(mid, y - 8, name, 11, anchor="middle")]
    a, b, label = site
    mid = (x(a) + x(b)) / 2
    out += [f'<rect x="{mid - 3:.1f}" y="{y - 3}" width="6" height="20" fill="{FILL["false"]}" stroke="#9A6A00" stroke-dasharray="3 2"/>',
            text(mid + 3, y - 8, label, 11, anchor="end")]
    for a, b, label in sreads:
        right = x(a) > WIDTH / 2                                     # a bar in the right half carries its label right-aligned
        out += [f'<rect x="{x(a):.1f}" y="{y + 26}" width="{(b - a) * scale:.1f}" height="9" fill="#FFFFFF" stroke="{INK}"/>',
                text(x(b) if right else x(a), y + 49, label, 11, MUTED, anchor="end" if right else "start")]
    return out


def sequence_line(y: float, label: str, seq: str, runs: list[tuple[int, int, str]]) -> list[str]:
    """One line of sequence in fixed-width type: its label above it, then the bases with the runs (start, end, kind)
    on a coloured ground. Every piece of text is set to CHAR pixels per base, so the grounds fit under the bases."""
    out = [text(MARGIN, y - 16, label, 11, MUTED)]
    edges = sorted({0, len(seq), *[e for a, b, _ in runs for e in (a, b)]})
    for a, b in zip(edges, edges[1:]):
        k = next((k for s, e, k in runs if s <= a and b <= e), None)
        x = MARGIN + a * CHAR
        if k:
            out.append(f'<rect x="{x:.1f}" y="{y - 12}" width="{(b - a) * CHAR:.1f}" height="16" fill="{FILL[k]}"/>')
        out.append(f'<text x="{x:.1f}" y="{y}" font-family="Menlo, Consolas, \'DejaVu Sans Mono\', monospace" font-size="12" '
                   f'fill="{"#FFFFFF" if k == "adapter" else INK}" textLength="{(b - a) * CHAR:.1f}" lengthAdjust="spacingAndGlyphs">{seq[a:b]}</text>')
    return out


def window(seq: str, lo: int, marks: list[tuple[str, int, int, str]], a: int, b: int) -> tuple[str, list[tuple[int, int, str]]]:
    """The shown sequence from SEQ_FLANK bases before shown position a to SEQ_FLANK after b, with the marks that fall in it."""
    w0, w1 = max(a - SEQ_FLANK, 0), min(b + SEQ_FLANK, len(seq))
    return seq[w0:w1], [(max(s, w0) - w0, min(e, w1) - w0, k) for _, s, e, k in marks if s < w1 and e > w0]


def drawing(name: str, row: dict, what: str, cut: dict, whole: dict) -> str:
    """The drawing of one position: the read skera cuts and the read it leaves whole, to one scale, with their S-reads,
    and the sequence at the real adapter, at the cut and at the uncut copy. cut and whole: zm, seq (the shown sequence),
    marks (features in shown coordinates), molecules and sreads (shown coordinates), site (shown start and end)."""
    scale = (WIDTH - 2 * MARGIN) / max(len(cut["seq"]), len(whole["seq"]))
    letter, n = row["letter"], cut["site"][1] - cut["site"][0]
    real = next(m for m in cut["marks"] if m[3] == "adapter" and m[1] > 0 and m[2] < len(cut["seq"]) - 1)
    out = [text(MARGIN, 26, f"{name}, {row['position']}: skera cuts inside the cDNA", 15, weight="bold"),
           text(MARGIN, 45, f"skera removes {what}", 12),
           text(MARGIN, 61, f"when this sequence lies in the molecule after adapter {letter}, and leaves it whole in the other slots.", 12),
           text(MARGIN, 92, f"Read {cut['zm']}: skera does not cut at the real adapter {letter} and cuts {n} bases out of the next molecule", 12, weight="bold")]
    out += track(116, 0, scale, cut["marks"], cut["molecules"], cut["sreads"], (*cut["site"], f"{n} bases removed"))
    out.append(text(MARGIN, 202, f"Read {whole['zm']}: the same sequence in the molecule between adapters {whole['left']} and {whole['right']} is left whole", 12, weight="bold"))
    out += track(226, 0, scale, whole["marks"], whole["molecules"], whole["sreads"], (*whole["site"], "same bases, not cut"))
    for y, label, part, (a, b) in ((322, f"Read {cut['zm']}, at the real adapter {letter} (TSO of the first molecule, adapter, Read1 of the second)", cut, real[1:3]),
                                   (368, f"Read {cut['zm']}, at the cut: the {n} bases skera removes", cut, cut["site"]),
                                   (414, f"Read {whole['zm']}, the same sequence in another slot: not cut", whole, whole["site"])):
        out += sequence_line(y, label, *window(part["seq"], 0, part["marks"], a, b))
    key = [("adapter", "adapter"), ("tso", "TSO"), ("r1", "Read1"), ("false", "bases skera removes"), ("molecule", "cDNA molecule")]
    x = MARGIN
    for k, label in key:
        out += [f'<rect x="{x}" y="440" width="12" height="12" fill="{FILL[k]}"/>', text(x + 17, 450, label, 11, MUTED)]
        x += 30 + 6.2 * len(label)
    out.append(text(x + 10, 450, "white bars: the S-reads skera writes", 11, MUTED))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} 466" width="{WIDTH}" height="466" role="img">\n'
            f'<title>{escape(name)}: a skera false cut at transcript sequence</title>\n<rect width="{WIDTH}" height="466" fill="#FFFFFF"/>\n' + "\n".join(out) + "\n</svg>\n")


def pick_positions(positions: pl.DataFrame) -> list[dict]:
    """The position with most false cuts for each of the two letters that most positions carry, most cuts first."""
    letters = positions.group_by("letter").agg(pl.len(), pl.col("false_cuts").sum()).sort(["len", "false_cuts"], descending=True)["letter"][:2]
    rows = [positions.filter(pl.col("letter") == x).sort(["false_cuts", "position"], descending=[True, False]).row(0, named=True) for x in letters]
    return sorted(rows, key=lambda r: -r["false_cuts"])


def main(argv: list[str] | None = None) -> None:
    config = load_config(Path(__file__).resolve().parent.parent / "study" / "study.toml")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites-dir", required=True, help="output folder of study/analyses/false_cut_sites.py")
    ap.add_argument("--calibration-dir", default=config.get("calibration_dir"), help="calibration folder (the first 200,000 ND HiFi reads)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent), help="folder for false_cut_sites.fasta and false_cut_sites.html")
    args = ap.parse_args(argv)
    if not args.calibration_dir or args.calibration_dir.startswith("<"):
        ap.error("no calibration folder: give --calibration-dir or set calibration_dir in study/study.local.toml")
    cal, sites_dir, out_dir = Path(args.calibration_dir), Path(args.sites_dir), Path(args.out)
    truth = cal / "nd_first200k_truth"
    out_dir.mkdir(parents=True, exist_ok=True)

    positions = pl.read_csv(sites_dir / "false_cut_positions.tsv", separator="\t")
    sites = pl.read_csv(sites_dir / "work" / "sites.tsv", separator="\t").filter(pl.col("kind") == "false_cut")
    found = pl.read_csv(sites_dir / "work" / "copies.tsv", separator="\t")
    seg = (pl.read_parquet(truth / "annot_segments.parquet", columns=["zm", "source", "start", "end", "end_class", "internal", "left_token", "right_token"])
           .filter(pl.col("source") == "hifi").drop("source").with_columns(pl.col("zm").cast(pl.Int64), pl.col("start", "end").cast(pl.Int64)))
    feat = (pl.read_parquet(truth / "read_features.parquet").filter(pl.col("source") == "hifi")
            .with_columns(pl.col("zm").cast(pl.Int64), pl.col("start", "end").cast(pl.Int64)).sort("zm", "start"))
    sk = pl.read_parquet(truth / "segments.parquet").with_columns(pl.col("zm").cast(pl.Int64)).sort("zm", "qs")
    cuts_per_read = sites.group_by("zm").len()
    with_cut = set(sites["zm"].to_list())

    def molecules(zm: int) -> list[dict]:
        return seg.filter(pl.col("zm") == zm).sort("start").to_dicts()

    def features(zm: int, lo: int, hi: int) -> list[tuple[str, int, int]]:
        return [(n + ("'" if s == "-" else ""), a, b) for n, s, a, b in
                feat.filter((pl.col("zm") == zm) & (pl.col("start") >= lo) & (pl.col("end") <= hi)).select("name", "strand", "start", "end").iter_rows()]

    def sreads(zm: int) -> list[tuple[int, int, int, int]]:
        return sk.filter(pl.col("zm") == zm).select("qs", "qe", "dl", "dr").rows()

    def good(m: dict) -> bool:
        return m["end_class"] == "proper" and not m["internal"] and MOLECULE_BP[0] <= m["end"] - m["start"] <= MOLECULE_BP[1]

    picks = []
    for row in pick_positions(positions):
        letter = row["letter"]
        here = sites.filter(pl.col("class").is_in(TEMPLATED) & (pl.col("chrom") == row["chrom"]) & (pl.col("ref_pos") == row["ref_pos"])
                            & (pl.col("left_token") == letter))
        one = here.join(cuts_per_read.filter(pl.col("len") == 1), on="zm").sort("zm")
        cut = None
        for c in one.iter_rows(named=True):
            mols = molecules(c["zm"])
            i = next(k for k, m in enumerate(mols) if m["start"] == c["start"])
            real = feat.filter((pl.col("zm") == c["zm"]) & (pl.col("kind") == "MAS") & (pl.col("name") == letter) & (pl.col("strand") == "+")
                               & ((pl.col("end") - c["start"]).abs() <= EDGE) & (pl.col("edits") == 0))
            s = sreads(c["zm"])
            wrote = [x for x in s if abs(x[1] - c["cut_start"]) <= EDGE] + [x for x in s if abs(x[0] - c["cut_end"]) <= EDGE]
            if (i > 0 and good(mols[i]) and good(mols[i - 1]) and real.height == 1 and mols[i - 1]["right_token"] == letter and len(wrote) == 2
                    and abs(wrote[0][0] - mols[i - 1]["start"]) <= EDGE and abs(wrote[1][1] - mols[i]["end"]) <= EDGE):
                cut = (c, mols[i - 1], mols[i], wrote)
                break
        if cut is None:
            raise SystemExit(f"no cut example for {row['position']}")
        other = found.filter((pl.col("position") == row["position"]) & (pl.col("slot") == SLOTS[2]) & ~pl.col("cut")
                             & ~pl.col("zm").is_in(list(with_cut))).sort("zm", "start")
        whole = None
        for zm, p in other.select("zm", "start").iter_rows():
            m = next((m for m in molecules(zm) if m["start"] <= p < m["end"]), None)
            if (m and good(m) and not (m["left_token"] or "'").endswith("'") and not (m["right_token"] or "'").endswith("'")
                    and any(abs(qs - m["start"]) <= EDGE and abs(qe - m["end"]) <= EDGE for qs, qe, _, _ in sreads(zm))):
                whole = (zm, p, m)
                break
        if whole is None:
            raise SystemExit(f"no uncut example for {row['position']}")
        picks.append((row, cut, whole))

    want = {c[0]["zm"] for _, c, _ in picks} | {w[0] for _, _, w in picks}
    seqs = {r.get_tag("zm"): r.query_sequence for r in iter_bam(cal / "nd_first200k.hifi.nomod.bam", keep=want.__contains__)}

    def render(zm: int, lo: int, hi: int, extra: list[tuple[str, int, int]]) -> tuple[str, list[str], list[tuple[str, int, int, str]]]:
        """The shown sequence (adapters and the extra marks uppercase), the feature list of the header and the features in shown coordinates."""
        seq = list(seqs[zm][lo:hi].lower())
        marks = sorted(features(zm, lo, hi) + extra, key=lambda x: x[1])
        for n, a, b in marks:
            if kind(n) in ("adapter", "false"):
                seq[a - lo:b - lo] = [x.upper() for x in seq[a - lo:b - lo]]
        return "".join(seq), [f"{n} {a - lo + 1}-{b - lo}" for n, a, b in marks], [(n, a - lo, b - lo, kind(n)) for n, a, b in marks]

    def adapter_span(zm: int, token: str, near: int) -> tuple[int, int]:
        """Read coordinates of the adapter named by token that starts or ends within EDGE bp of near."""
        f = feat.filter((pl.col("zm") == zm) & (pl.col("kind") == "MAS") & (pl.col("name") == token.rstrip("'"))
                        & (((pl.col("start") - near).abs() <= EDGE) | ((pl.col("end") - near).abs() <= EDGE)))
        return f["start"][0], f["end"][0]

    records, drawings = [], {}
    for row, (c, first, second, wrote), (zm2, p2, m2) in picks:
        zm, letter = c["zm"], row["letter"]
        name = row.get("gene") or row["position"].replace(":", "_")
        removed = seqs[zm][c["cut_start"]:c["cut_end"]]
        edits, strand = local_edits(removed, letter)
        adapter = f"adapter {letter} {MAS[letter]}" if strand == "+" else f"the reverse complement of adapter {letter}, {revcomp(MAS[letter])}"
        lo, hi = adapter_span(zm, first["left_token"], first["start"])[0], adapter_span(zm, second["right_token"], second["end"])[1]
        what = (f"{removed} ({len(removed)} bases, {edits} edit{'s' if edits != 1 else ''} from a part of {adapter}), "
                f"transcript position {row['position']}")
        s, f, mk = render(zm, lo, hi, [("removed", c["cut_start"], c["cut_end"])])
        f = [x.replace(f"{letter} ", f"{letter}(real) ", 1) if x.startswith(f"{letter} ") else x for x in f]
        (a1, b1, dl1, dr1), (a2, b2, dl2, dr2) = wrote
        records.append((f"{name}_cut {SAMPLE} zm={zm} read positions {lo + 1}-{hi} of {len(seqs[zm])} (adapter {first['left_token']} to adapter "
                        f"{second['right_token']}) | UPPERCASE: adapters and the bases skera removes; TSO and Read1 positions listed below | skera does not cut at "
                        f"the real adapter {letter} (exact match) and removes {what}, inside the next molecule | skera S-reads here: {a1 - lo + 1}-{b1 - lo} "
                        f"({MAS_ORDER[dl1]} to {MAS_ORDER[dr1]}); {a2 - lo + 1}-{b2 - lo} ({MAS_ORDER[dl2]} to {MAS_ORDER[dr2]}). This position: "
                        f"{row['false_cuts']} false cuts in the calibration set; skera cuts {row['cut_after']} of its {row['copies_after']} copies in the "
                        f"molecule after adapter {letter} and {row['cut_other']} of {row['copies_other']} in other slots | " + ", ".join(f), s, mk, "cut", name))
        shown_cut = {"zm": zm, "seq": s, "marks": mk, "molecules": [(first["start"] - lo, first["end"] - lo), (second["start"] - lo, second["end"] - lo)],
                     "sreads": [(a1 - lo, b1 - lo, f"S-read {MAS_ORDER[dl1]} to {MAS_ORDER[dr1]}: a chimera, {b1 - a1:,} bases"),
                                (a2 - lo, b2 - lo, f"S-read {MAS_ORDER[dl2]} to {MAS_ORDER[dr2]}: a fragment, {b2 - a2:,} bases")],
                     "site": (c["cut_start"] - lo, c["cut_end"] - lo)}
        what_short = f"{removed} ({len(removed)} bases, {edits} edit{'s' if edits != 1 else ''} from a part of {adapter})"
        s, f, mk = render(zm, a1, b1, [])
        records.append((f"{name}_cut_chimera {SAMPLE} zm={zm} read positions {a1 + 1}-{b1} | UPPERCASE: adapters; TSO and Read1 positions listed below | the S-read "
                        f"skera writes before the cut and labels {MAS_ORDER[dl1]} to {MAS_ORDER[dr1]}: one whole molecule, the real adapter {letter} and the first "
                        f"{c['cut_start'] - second['start']} bases of the next molecule | " + ", ".join(f), s, mk, "cut_chimera", name))
        s, f, mk = render(zm, a2, b2, [])
        records.append((f"{name}_cut_fragment {SAMPLE} zm={zm} read positions {a2 + 1}-{b2} | TSO and Read1 positions listed below | the S-read skera writes "
                        f"after the cut and labels {MAS_ORDER[dl2]} to {MAS_ORDER[dr2]}: the last {second['end'] - c['cut_end']} bases of the cut molecule, "
                        f"without its Read1 end and cell label | " + (", ".join(f) or "no TSO or Read1 found"), s, mk, "cut_fragment", name))
        lo2, hi2 = adapter_span(zm2, m2["left_token"], m2["start"])[0], adapter_span(zm2, m2["right_token"], m2["end"])[1]
        same = seqs[zm2][p2:p2 + len(removed)]
        s, f, mk = render(zm2, lo2, hi2, [("same_bases", p2, p2 + len(removed))])
        qs, qe = next((qs, qe) for qs, qe, _, _ in sreads(zm2) if abs(qs - m2["start"]) <= EDGE and abs(qe - m2["end"]) <= EDGE)
        records.append((f"{name}_not_cut {SAMPLE} zm={zm2} read positions {lo2 + 1}-{hi2} of {len(seqs[zm2])} (adapter {m2['left_token']} to adapter "
                        f"{m2['right_token']}) | UPPERCASE: adapters and the bases skera removes in other reads; TSO and Read1 positions listed below | the same "
                        f"transcript sequence, with {same} at {p2 - lo2 + 1}-{p2 - lo2 + len(removed)}, in the molecule between adapters {m2['left_token']} and "
                        f"{m2['right_token']}: skera does not cut and writes the molecule as one S-read, {qs - lo2 + 1}-{qe - lo2} | " + ", ".join(f),
                        s, mk, "not_cut", name))
        shown_whole = {"zm": zm2, "seq": s, "marks": mk, "molecules": [(m2["start"] - lo2, m2["end"] - lo2)], "left": m2["left_token"],
                       "right": m2["right_token"], "sreads": [(qs - lo2, qe - lo2, f"one S-read, {qe - qs:,} bases: the whole molecule")],
                       "site": (p2 - lo2, p2 - lo2 + len(removed))}
        drawings[name] = drawing(name, row, what_short, shown_cut, shown_whole)

    with open(out_dir / "false_cut_sites.fasta", "w") as fh:
        for header, s, _, _, _ in records:
            fh.write(f">{header}\n" + "\n".join(s[i:i + WRAP] for i in range(0, len(s), WRAP)) + "\n")
    page = [HEAD]
    for header, s, mk, what, name in records:
        parts = header.split(" | ")
        page.append(f"<h2>{name}: {TITLE[what]}</h2><p class='note'>{parts[0]}</p><ul>" + "".join(f"<li>{x}</li>" for x in parts[1:-1]) + "</ul>")
        page.append(f"<pre>{html_sequence(s, mk, WRAP, PAGE_LABEL)}</pre>")
    page.append("</main></body></html>")
    (out_dir / "false_cut_sites.html").write_text("\n".join(page))
    for name, svg in drawings.items():
        (out_dir / f"false_cut_sites_{name}.svg").write_text(svg)
    print(out_dir / "false_cut_sites.fasta", [(r[0].split()[0], len(r[1])) for r in records])


if __name__ == "__main__":
    main()
