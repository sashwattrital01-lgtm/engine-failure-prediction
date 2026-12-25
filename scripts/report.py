import json
from pathlib import Path
from textwrap import wrap

import pandas as pd
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas
from src.fleet.core import policy

root = Path("data/processed")
r = json.loads((root / "results.json").read_text())
f = pd.read_csv(root / "fleet.csv")
out = "reports/fd001_executive_brief.pdf"
c = Canvas(out, pagesize=(600, 780))
c.setTitle("Flightline | FD001 executive brief")
ink = "#10263C"
teal = "#006E66"


def text(x, y, msg, size=12, color=ink, font="Helvetica"):
    c.setFillColor(color)
    c.setFont(font, size)
    assert c.stringWidth(msg, font, size) <= 560 - x, msg
    c.drawString(x, y, msg)


def page(n, title):
    c.setFillColor(ink)
    c.rect(0, 630, 600, 150, fill=1, stroke=0)
    text(
        42,
        732,
        "FLIGHTLINE    /    FD001                                  DECISION BRIEF     0"
        + str(n),
        11,
        "#66E6CE",
        "Helvetica-Bold",
    )
    text(42, 667, title, 27, "#FFFFFF", "Helvetica-Bold")
    text(
        42,
        33,
        "NASA C-MAPSS    /    Simulated turbofans                                     Research use only",
        10,
        teal,
    )


def section(y, title, body):
    text(42, y, title, 17, teal, "Helvetica-Bold")
    for i, line in enumerate(wrap(body, 80)):
        text(42, y - 27 - i * 18, line)


page(1, "Which engines need a closer look?")
section(
    573,
    "The decision",
    "A planner has one observation point per engine. Flag units predicted to have at most 30 cycles left and count how many near-term failures escape inspection.",
)
section(
    442,
    "21 of 25 near-term failures flagged",
    "Boosting flagged 22 engines and missed four events. The LSTM flagged 20 engines and missed seven. Carry boosting into another simulation study while retaining the LSTM as a comparator for costly late predictions.",
)
section(
    301,
    "What the sample represents",
    "NASA simulated one operating condition and one fault mode. FD001 contains 20,631 training rows through failure and 13,096 truncated test rows. Each partition contains 100 engines. Only the last observation per test engine enters the benchmark.",
)
section(
    152,
    "Decision boundary",
    "This replay cannot authorize maintenance. The recorded outcomes do not show what would have happened after an inspection.",
)
c.showPage()
page(2, "Two metrics favor different models")
section(
    572,
    "How the benchmark works",
    "Fit on 80 engines and validate on 20 separate units. Select and scale 14 sensors on fitting units only. Compare 30-cycle sequences with their latest values, means and short-term changes. Cap training life at 125 cycles. Score uncapped test labels.",
)
text(
    42,
    440,
    "Model         RMSE      MAE       R2      Bias         NASA",
    12,
    teal,
    "Courier-Bold",
)
for i, (name, row) in enumerate(r["scores"].items()):
    text(
        42,
        406 - i * 32,
        f"{name:<10}{row['RMSE']:8.2f}{row['MAE']:9.2f}{row['R2']:9.3f}{row['bias']:10.2f}{row['NASA']:13.2f}",
        12,
        ink,
        "Courier",
    )
section(
    245,
    "How to read the tradeoff",
    "Boosting minimizes root mean squared error in cycles. The LSTM has the lowest NASA penalty, which grows faster for overestimated remaining life. Positive bias means too much life predicted on average.",
)
section(
    115,
    "Why the difference is uncertain",
    "Only one split and seed were evaluated. Eleven test labels exceed the prediction cap. Small differences may change on a new fleet.",
)
c.showPage()
page(3, "Inspection workload and exposure")
section(
    574,
    "Illustrative costs per 100 engines",
    "Charge one unit per inspection, ten extra per false alert and 100 per missed failure. Assume every correct alert prevents the failure. Ignore shared maintenance expense. These are scenario units, not measured savings.",
)
for j, name in enumerate(["No alerts", "Constant", "Ridge", "LSTM", "Boost"]):
    cost = policy(f.truth.values, f[name].values if j else f.Constant.values)["cost"]
    y = 435 - 42 * j
    text(42, y, name)
    c.setFillColor(teal if j > 1 else "#8799AF")
    c.rect(135, y - 2, cost * 0.13, 13, fill=1, stroke=0)
    text(475, y, str(cost))
section(
    203,
    "Where the scenario breaks",
    "Repeated alerts, imperfect inspections, repair queues and changing fault modes could reverse the cost ranking. A snapshot cannot measure first-warning lead time.",
)
section(
    100,
    "Next experiment",
    "Set a workload limit, select a threshold on validation endpoints and freeze it before testing across new operating conditions.",
)
c.save()
pages = PdfReader(out).pages
assert len(pages) == 3
for p, key in zip(pages, ["planner", "RMSE", "Illustrative"]):
    assert key in p.extract_text()
