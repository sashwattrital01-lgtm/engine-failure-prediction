"""An engine position chart. Cells encode engine number and the selected action."""

from collections import Counter
from html import escape

COLORS = {"Inspect": "#ffbd52", "Defer": "#ff8561", "Monitor": "#234260"}


def board(plan):
    positions = plan.sort_values("unit")
    counts = Counter(plan.action)
    tiles = []
    for n, row in enumerate(positions.itertuples()):
        x, y = 28 + n % 20 * 46, 78 + n // 20 * 35
        ink = "#ecf5ff" if row.action == "Monitor" else "#111f2d"
        shape = f'<rect x="{x}" y="{y}" width="39" height="28" rx="4" fill="{COLORS[row.action]}"/>'
        if row.action == "Defer":
            shape += f'<path d="M{x + 29} {y} h10 v10 Z" fill="#101f31"/>'
        if row.action == "Inspect":
            shape += (
                f'<path d="M{x + 6} {y + 23} h27" stroke="#8e5b0b" stroke-width="1.7"/>'
            )
        tiles.append(
            f'<g><title>Engine {row.unit:03d} · {row.estimate:.1f} cycles · {escape(row.action)}</title>{shape}<text x="{x + 19.5}" y="{y + 18}" fill="{ink}" font-size="12" text-anchor="middle">{row.unit:03d}</text></g>'
        )
    legend = "".join(
        f'<rect x="{510 + idx * 150}" y="34" width="11" height="11" rx="2" fill="{color}"/><text x="{530 + idx * 150}" y="44" fill="#e6eff8" font-size="13">{action} {counts[action]}</text>'
        for idx, (action, color) in enumerate(COLORS.items())
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="972" height="270" viewBox="0 0 972 270" font-family="monospace">
    <rect width="972" height="270" rx="12" fill="#10283f"/>
    <path d="M26 61 H942" stroke="#35536c"/>
    <text x="28" y="44" fill="#fbfdff" font-size="17" letter-spacing="2">FD001   /   ENGINE INDEX</text>{legend}{"".join(tiles)}</svg>"""
