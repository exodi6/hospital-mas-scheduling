"""Fill the course 3MT slide template with numbers from results/summary.json.

    python paper/build_slides.py <template.pptx> <out.pptx>
"""
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from lxml import etree
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
C = S["conditions"]
TEXT = json.loads((Path(__file__).parent / "slides_text.json").read_text(encoding="utf-8"))


def ms(c, m, digits=2):
    return f"{C[c][m]['mean']:.{digits}f} ± {C[c][m]['sd']:.{digits}f}"


def set_text(shape, lines):
    """Replace text keeping the first run's formatting of each paragraph."""
    tf = shape.text_frame
    paras = list(tf.paragraphs)
    for i, line in enumerate(lines):
        if i < len(paras):
            p = paras[i]
            runs = p.runs
            if runs:
                runs[0].text = line
                for r in runs[1:]:
                    r.text = ""
            else:
                p.text = line
        else:
            tf.add_paragraph().text = line
    for p in paras[len(lines):]:
        p._p.getparent().remove(p._p)


def delete(shape):
    shape._element.getparent().remove(shape._element)


NS = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
COLORS = ["4472C4", "ED7D31", "A5A5A5", "FFC000", "5B9BD5"]  # default Office colours


def plain_text(shape):
    """Body text in plain black, like a default PowerPoint text box."""
    for p in shape.text_frame.paragraphs:
        for r in p.runs:
            r.font.color.rgb = RGBColor(0, 0, 0)


def retitle(chart, text):
    for t in chart._chartSpace.iterfind(".//c:title//a:t", NS):
        t.text = text
        text = ""


def recolor(chart):
    for i, ser in enumerate(chart.plots[0].series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = RGBColor.from_string(COLORS[i % len(COLORS)])


def set_errbars(chart, sds):
    """Custom +/- error bars (one list of SDs per series); copies the template's bar style."""
    sers = chart._chartSpace.findall(".//c:ser", NS)
    proto = chart._chartSpace.find(".//c:errBars", NS)
    for ser, vals in zip(sers, sds):
        for old in ser.findall("c:errBars", NS):
            ser.remove(old)
        eb = deepcopy(proto)
        for tag in ("plus", "minus"):
            lit = eb.find(f"c:{tag}/c:numLit", NS)
            for pt in lit.findall("c:pt", NS):
                lit.remove(pt)
            lit.find("c:ptCount", NS).set("val", str(len(vals)))
            for k, v in enumerate(vals):
                pt = etree.SubElement(lit, f"{{{NS['c']}}}pt", idx=str(k))
                etree.SubElement(pt, f"{{{NS['c']}}}v").text = f"{v:.3f}"
        ser.find("c:cat", NS).addprevious(eb)


def add_backup(prs, title, bullets=None, rows=None, note=""):
    """Plain extra slide for Q&A / the 10-minute version: title, black bullets, simple grey-header table."""
    from pptx.util import Emu, Pt
    layout = next(l for l in prs.slide_layouts if l.name == "CONTENT")
    sl = prs.slides.add_slide(layout)
    for ph in sl.placeholders:
        if ph.placeholder_format.idx == 100:
            ph.text_frame.text = title
    top = Emu(1400000)
    if bullets:
        h = Emu(4600000 if not rows else 1500000)
        tb = sl.shapes.add_textbox(Emu(731520), top, Emu(10700000), h)
        tf = tb.text_frame
        tf.word_wrap = True
        for i, line in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = "\u2022 " + line
            p.space_after = Pt(6)
            for r in p.runs:
                r.font.size = Pt(18)
                r.font.color.rgb = RGBColor(0, 0, 0)
        top = Emu(top + h + 100000)
    if rows:
        nr, nc = len(rows), len(rows[0])
        gt = sl.shapes.add_table(nr, nc, Emu(731520), top, Emu(10700000), Emu(370000 * nr))
        t = gt.table
        tblPr = gt._element.graphic.graphicData.tbl.tblPr
        tblPr.set("bandRow", "0")
        if nc == 3:   # long labels in the first column
            t.columns[0].width, t.columns[1].width, t.columns[2].width = Emu(5700000), Emu(2500000), Emu(2500000)
        for r_i, row in enumerate(rows):
            for c_i, val in enumerate(row):
                cell = t.cell(r_i, c_i)
                cell.text = str(val)
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xD9, 0xD9, 0xD9) if r_i == 0 else RGBColor(0xFF, 0xFF, 0xFF)
                for p in cell.text_frame.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(15)
                        r.font.bold = r_i == 0
                        r.font.color.rgb = RGBColor(0, 0, 0)
    if note:
        ns = sl.notes_slide
        if ns.notes_text_frame is None:   # template notes master has no body placeholder: copy one
            src = prs.slides[0].notes_slide.notes_placeholder
            ns.shapes._spTree.append(deepcopy(src._element))
        ns.notes_text_frame.text = note
    return sl


def main(tpl, out):
    prs = Presentation(tpl)
    for layout in prs.slide_layouts:
        for shp in layout.shapes:
            if shp.has_text_frame and "Team [n]" in shp.text_frame.text:
                for para in shp.text_frame.paragraphs:
                    for r in para.runs:
                        r.text = r.text.replace("Team [n]", "Team 4")
    s1, s2, s3 = prs.slides
    sh = {x.name: x for x in s1.shapes}
    set_text(sh["Text 0"], [TEXT["s1_title"]])
    set_text(sh["Question line"], [TEXT["s1_question"]])
    tiers = ["typical", "hard", "dynamic", "infeasible"]
    cd = CategoryChartData()
    cd.categories = ["Typical", "Hard", "Dynamic", "Infeasible", "All"]
    for c, name in [("NA", "Rules + CP-SAT"), ("SA-A", "Single agent"), ("MAS-A", "Multi-agent")]:
        cd.add_series(name, [round(C[c]["by_tier"][t]["mean"], 3) for t in tiers] + [round(C[c]["success"]["mean"], 3)])
    ch = sh["results-chart"].chart
    ch.replace_data(cd)
    set_errbars(ch, [[C[c]["by_tier"][t]["sd"] for t in tiers] + [C[c]["success"]["sd"]] for c in ["NA", "SA-A", "MAS-A"]])
    retitle(ch, "Success rate by case group (mean of 3 seeds, error bar = SD)")
    recolor(ch)
    t = sh["Table 0"].table
    rows = [["", "Single agent", "Multi-agent"],
            ["Success (pass@1)", ms("SA-A", "success"), ms("MAS-A", "success")],
            ["pass³ (3/3 seeds)", f"{C['SA-A']['pass^3']:.2f}", f"{C['MAS-A']['pass^3']:.2f}"],
            ["Tokens / case", f"{C['SA-A']['tokens']['mean']:,.0f}", f"{C['MAS-A']['tokens']['mean']:,.0f}"]]
    for r, row in enumerate(rows):
        for k, val in enumerate(row):
            cell = t.cell(r, k)
            set_text(cell, [val])
            if r == 0:   # plain header row instead of the dark styled one
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
                plain_text(cell)
    set_text(sh["Text 1"], [TEXT["s1_spread"]])
    delete(sh["Shape 2"])
    delete(sh["Text 3"])
    s1.notes_slide.notes_text_frame.text = TEXT["s1_notes"]

    sh = {x.name: x for x in s2.shapes}
    set_text(sh["Text 0"], [TEXT["s2_title"]])
    errs = S["errors_primary"]   # one main cause per failed run, as in Table VIII
    labels = TEXT["s2_labels"]
    cd = CategoryChartData()
    cd.categories = [l[1] for l in labels]
    series = TEXT.get("s2_series", [["NA", "Rules + CP-SAT"], ["SA-A", "Single agent"], ["MAS-A", "Multi-agent"]])
    for c, name in series:
        cd.add_series(name, [errs[c][l[0]] for l in labels])
    ch = sh["Chart 0"].chart
    ch.replace_data(cd)
    retitle(ch, "Main cause of each failed run (out of 72 runs)")
    recolor(ch)
    set_text(sh["Text 3"], TEXT["s2_box"])
    # plain look: no icon, no rounded panel, black text
    txt = sh["Text 3"]
    txt.top = sh["Shape 1"].top
    txt.height = 5800000 - txt.top
    plain_text(txt)
    for name in ("Shape 1", "Shape 2", "Image 0"):
        delete(sh[name])
    delete(sh["Shape 4"])
    delete(sh["Text 5"])
    s2.notes_slide.notes_text_frame.text = TEXT["s2_notes"]

    sh = {x.name: x for x in s3.shapes}
    set_text(sh["Text 2"], TEXT["s3_l1"])
    set_text(sh["Text 4"], TEXT["s3_l2"])
    set_text(sh["Text 6"], TEXT["s3_l3"])
    for name in ("Shape 1", "Image 0", "Shape 3", "Image 1", "Shape 5", "Image 2"):
        delete(sh[name])
    for name in ("Text 2", "Text 4", "Text 6"):
        sh[name].left = 731520
        sh[name].width = 10500000
        plain_text(sh[name])
    set_text(sh["Team and links"], TEXT["s3_team"])
    delete(sh["Template note box"])
    delete(sh["Template note text"])
    s3.notes_slide.notes_text_frame.text = TEXT["s3_notes"]

    # ---- backup slides (Q&A, or the 10-minute version of the talk)
    comp = S["component"]
    pct = lambda a, b: f"{a}/{b} ({100 * a / b:.1f}%)" if b else "-"
    for bk in TEXT["backup"]:
        rows = None
        if bk.get("table") == "ablation":
            rows = [["Condition", "Success", "pass\u00b3", "Tokens / case", "Latency (s)"]]
            for c, name in [("MAS-A", "Four agents (A)"), ("MAS-A-noReviewer", "  without reviewer"),
                            ("MAS-A-noMatching", "  without matching agent"), ("MAS-matchB", "  matching agent on B"),
                            ("SA-B", "Single agent (B)"), ("MAS-B", "Four agents (B)")]:
                rows.append([name, ms(c, "success", 3), f"{C[c]['pass^3']:.2f}", f"{C[c]['tokens']['mean']:,.0f}",
                             f"{C[c]['latency_s']['mean']:.1f}"])
        elif bk.get("table") == "component":
            u, k = comp["understanding"], comp["checking"]
            rows = [["Component", "Result", "Second number"],
                    ["NA parser: spec correct (booking cases)", pct(u["NA"]["all_ok"], u["NA"]["book_n"]), "-"],
                    ["Matching agent A: spec / intent correct", pct(u["MAS-A"]["all_ok"], u["MAS-A"]["book_n"]),
                     pct(u["MAS-A"]["intent_ok"], u["MAS-A"]["intent_n"])],
                    ["Matching agent B: spec / intent correct", pct(u["MAS-B"]["all_ok"], u["MAS-B"]["book_n"]),
                     pct(u["MAS-B"]["intent_ok"], u["MAS-B"]["intent_n"])]]
            for c, name in [("SA-A", "SA-A self-check"), ("MAS-A", "MAS-A reviewer"), ("MAS-B", "MAS-B reviewer")]:
                r = k[c]
                fails = r.get("fail_reject", 0) + r.get("fail_approve", 0)
                oks = r.get("ok_reject", 0) + r.get("ok_approve", 0)
                rows.append([name + ": errors flagged / false alarms", f"{r.get('fail_reject', 0)}/{fails}",
                             f"{r.get('ok_reject', 0)}/{oks}"])
        add_backup(prs, bk["title"], bk.get("bullets"), rows, bk.get("notes", ""))
    prs.save(out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
