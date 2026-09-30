"""Standalone SVG charts, written without a plotting library.

Colors are the dataviz reference palette's first two categorical slots, validated for light
and dark surfaces (worst adjacent CVD delta E 24.7 light / 26.8 dark). Dark mode follows the
viewer's `prefers-color-scheme`. Strokes and fills use separate classes: in SVG a CSS rule
beats a presentation attribute, so a shared class would fill the lines.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from html import escape

from core.eval.calibration import ReliabilityBin

_STYLE = """
  .surface { fill: #fcfcfb; } .grid { stroke: #e1e0d9; } .axis { stroke: #c3c2b7; }
  .title { fill: #0b0b0b; } .subtitle, .label { fill: #52514e; } .tick { fill: #898781; }
  .stroke-1 { stroke: #2a78d6; } .fill-1 { fill: #2a78d6; }
  .stroke-2 { stroke: #eb6834; } .fill-2 { fill: #eb6834; }
  .ring { stroke: #fcfcfb; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; } .grid { stroke: #2c2c2a; } .axis { stroke: #383835; }
    .title { fill: #ffffff; } .subtitle, .label { fill: #c3c2b7; }
    .stroke-1 { stroke: #3987e5; } .fill-1 { fill: #3987e5; }
    .stroke-2 { stroke: #d95926; } .fill-2 { fill: #d95926; }
    .ring { stroke: #1a1a19; }
  }
  text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  .tick { font-variant-numeric: tabular-nums; }
"""

_PLOT = 440  # square plot, so perfect calibration is a 45-degree line
_LEFT, _RIGHT, _TOP, _BOTTOM = 64, 120, 104, 56
_LABEL_GAP = 16  # end labels closer than this vertically would collide: the legend carries them


def reliability_svg(
    series: Mapping[str, Sequence[ReliabilityBin]], title: str, subtitle: str, x_label: str, y_label: str, unit: str
) -> str:
    """Reliability diagram: observed rate vs mean prediction per bin, one line per series (max 2).

    `unit` names what a bin counts ("shots", "games") in the hover text.
    """
    if not 1 <= len(series) <= 2:
        raise ValueError("the validated palette covers one or two series")
    top = _axis_max([item for bins in series.values() for item in bins])
    width, height = _LEFT + _PLOT + _RIGHT, _TOP + _PLOT + _BOTTOM
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}"'
        ' role="img" aria-labelledby="chart-title chart-desc">',
        f"<style>{_STYLE}</style>",
        f'<title id="chart-title">{escape(title)}</title>',
        f'<desc id="chart-desc">{escape(subtitle)}. Points above the diagonal are under-predicted.</desc>',
        f'<rect class="surface" width="{width}" height="{height}"/>',
        f'<text class="title" x="{_LEFT}" y="28" font-size="16" font-weight="600">{escape(title)}</text>',
        f'<text class="subtitle" x="{_LEFT}" y="50" font-size="13">{escape(subtitle)}</text>',
        *_legend(series),
        *_axes(top, x_label, y_label),
    ]
    for slot, (name, bins) in enumerate(series.items(), start=1):
        parts += _series(slot, name, bins, top, unit)
    parts += _end_labels(series, top)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _axis_max(bins: Iterable[ReliabilityBin]) -> float:
    """A tenth at or above every plotted value."""
    largest = max(max(item.mean_predicted, item.observed_rate) for item in bins)
    return max(math.ceil(largest * 10) / 10, 0.1)


def _x(value: float, top: float) -> float:
    return _LEFT + value / top * _PLOT


def _y(value: float, top: float) -> float:
    return _TOP + _PLOT - value / top * _PLOT


def _legend(series: Mapping[str, Sequence[ReliabilityBin]]) -> list[str]:
    parts, x = [], _LEFT
    for slot, name in enumerate(series, start=1):
        parts += [
            f'<line class="stroke-{slot}" x1="{x}" y1="76" x2="{x + 20}" y2="76" stroke-width="2"/>',
            f'<circle class="fill-{slot}" cx="{x + 10}" cy="76" r="4"/>',
            f'<text class="label" x="{x + 28}" y="80" font-size="12">{escape(name)}</text>',
        ]
        x += 28 + 7 * len(name) + 32
    return parts


def _axes(top: float, x_label: str, y_label: str) -> list[str]:
    parts = []
    step = 0.05 if top <= 0.2 else 0.1
    for index in range(round(top / step) + 1):
        value = index * step
        x, y = _x(value, top), _y(value, top)
        parts += [
            f'<line class="grid" x1="{_LEFT}" y1="{y:.1f}" x2="{_LEFT + _PLOT}" y2="{y:.1f}" stroke-width="1"/>',
            f'<line class="grid" x1="{x:.1f}" y1="{_TOP}" x2="{x:.1f}" y2="{_TOP + _PLOT}" stroke-width="1"/>',
            f'<text class="tick" x="{_LEFT - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end">{value:.0%}</text>',
            f'<text class="tick" x="{x:.1f}" y="{_TOP + _PLOT + 18}" font-size="11" text-anchor="middle">{value:.0%}</text>',
        ]
    corner_x, corner_y = _x(top, top), _y(top, top)
    parts += [
        f'<line class="axis" x1="{_LEFT}" y1="{_TOP + _PLOT}" x2="{corner_x:.1f}" y2="{corner_y:.1f}" stroke-width="1"/>',
        f'<text class="tick" x="{corner_x - 4:.1f}" y="{corner_y + 16:.1f}" font-size="11" text-anchor="end">'
        "perfect calibration</text>",
        f'<text class="label" x="{_LEFT + _PLOT / 2}" y="{_TOP + _PLOT + 42}" font-size="12" text-anchor="middle">'
        f"{escape(x_label)}</text>",
        f'<text class="label" transform="translate(18 {_TOP + _PLOT / 2}) rotate(-90)" font-size="12"'
        f' text-anchor="middle">{escape(y_label)}</text>',
    ]
    return parts


def _series(slot: int, name: str, bins: Sequence[ReliabilityBin], top: float, unit: str) -> list[str]:
    points = " ".join(f"{_x(b.mean_predicted, top):.1f},{_y(b.observed_rate, top):.1f}" for b in bins)
    parts = [
        f'<polyline class="stroke-{slot}" points="{points}" fill="none" stroke-width="2"'
        ' stroke-linejoin="round" stroke-linecap="round"/>'
    ]
    for index, item in enumerate(bins, start=1):
        cx, cy = _x(item.mean_predicted, top), _y(item.observed_rate, top)
        tip = (
            f"{name}, bin {index} of {len(bins)}: predicted {item.mean_predicted:.1%},"
            f" observed {item.observed_rate:.1%}, {item.count:,} {unit}"
        )
        parts.append(
            f"<g><title>{escape(tip)}</title>"
            f'<circle class="fill-{slot} ring" cx="{cx:.1f}" cy="{cy:.1f}" r="5" stroke-width="2"/>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="12" fill="transparent"/></g>'
        )
    return parts


def _end_labels(series: Mapping[str, Sequence[ReliabilityBin]], top: float) -> list[str]:
    """Name each line at its last point, unless the labels would collide."""
    ends = [(name, _x(bins[-1].mean_predicted, top), _y(bins[-1].observed_rate, top)) for name, bins in series.items()]
    if len(ends) == 2 and abs(ends[0][2] - ends[1][2]) < _LABEL_GAP:
        return []
    return [
        f'<text class="label" x="{x + 10:.1f}" y="{y + 4:.1f}" font-size="12">{escape(name)}</text>'
        for name, x, y in ends
    ]
