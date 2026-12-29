"""Build the offline result viewer from the original per-seed CSVs."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent


def rows(path):
    with (root / "experiments" / path).open(newline="") as f:
        return list(csv.DictReader(f))


def average(group, key):
    assert sorted(int(row["seed"]) for row in group) == [11, 29, 41, 67, 83]
    return mean(float(row[key]) for row in group)


data = [r for r in rows("training/reference/forecasts.csv")
        if (r["motion"], r["split"], r["pretrain"], r["model"], r["B"])
        == ("cycle", "test", "late", "mot", "2")]
scores = {n: average([r for r in data if int(r["A"]) == n], "mse")
          for n in sorted({int(r["A"]) for r in data})}
cache = rows("interventions/replay/metrics.csv")
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>How A’s history helps B predict</title>
<style>
body{margin:4vh auto;padding:0 5vw;max-width:740px;font:17px/1.55 system-ui;color:#182838}
a,summary,strong{color:#00675e} h1,h2{font-family:Georgia,serif;line-height:1.16}
h2{margin-top:1.5em}small{color:#526175}fieldset{border:0;padding:0;margin:1em 0}
legend{font-weight:600;margin-bottom:.5em}label,summary{cursor:pointer}
label{display:inline-block;min-width:2em;padding:.35em .1em;text-align:center;border:1px solid #afbbc2;margin:2px}
input{position:absolute;opacity:0}input:checked+label{background:#00675e;color:white}
input:focus-visible+label{outline:3px solid #e6a02c}section{display:none;margin-top:1em}
details{border-top:1px solid #ccc;padding:.7em 0}summary{font-weight:600}
output{font-variant-numeric:tabular-nums}p{margin:.6em 0}
"""
for n in scores:
    html += f"#a{n}:checked~#r{n}{{display:block}}"
html += """</style><body><a href="paper/mot_cross_modal_icl.pdf">Read the note ↗</a>
<h1>How A’s history helps B predict</h1>
<p>Two sensors observe the same circle motion through different maps.
B sees frames 14 and 15 and predicts its own reading at frame 16.
The sequence of angular increments repeats every six steps, so frames 9 and 10 reveal the turn B needs.</p>
<p><strong>Switch from 6 to 7 frames.</strong> B’s history stays fixed.</p>
<fieldset><legend>Frames visible to A</legend>"""
for n in scores:
    html += f'<input type="radio" name="history" id="a{n}" {"checked" if n == 6 else ""}><label for="a{n}">{n}</label>'
for n, val in scores.items():
    reason = "A sees the complete turn 9 → 10." if n >= 7 else "A misses the start of turn 9 → 10."
    html += f'<section id="r{n}">A sees frames {16-n}–15. {reason}<p><strong>B’s forecast MSE <output>{val:.5f}</output></strong> · At 6 frames {scores[6]:.5f}</p></section>'
html += """</fieldset><small>Lower is better. Frozen MoT with mixed-length pretraining.
Mean over five seeds, 2,048 test episodes per seed. Only evaluated lengths are shown.
<a href="experiments/training/reference/forecasts.csv">Forecast data</a></small>
<h2>What changes B’s forecast?</h2>
<p>With seven frames from A and two from B, change one factor and replace the affected KV records. Compare both forecasts with B’s new target.</p>"""
for key, title, desc in [
    ("remapA", "Change A’s observation map", "All seven A readings change. B’s target stays fixed and its forecast barely moves."),
    ("motion", "Change the shared turn", "Only A’s frame 9 changes in the visible history. B’s forecast follows the new turn."),
    ("flipB", "Change B’s observation map", "The two maps agree at frame 15. B’s frame 14 tells the model which map to use for frame 16.")]:
    group = [r for r in cache if r["case"] == key]
    old, new = (average(group, k) for k in ("original_forecast_mse", "MSE"))
    html += f'<details><summary>{title}</summary><p>{desc}</p><p>Original MSE {old:.5f} · Updated MSE {new:.5f}</p></details>'
html += """<small>Separate evaluation with 4,096 episodes per seed, averaged over five seeds.
<a href="experiments/interventions/replay/metrics.csv">Intervention data</a></small></body></html>"""
(root / "explore.html").write_text(html, encoding="utf-8")
