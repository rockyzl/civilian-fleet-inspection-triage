"""Generate the README figure from the measured T-056 forecast."""

from pathlib import Path
import json

base = Path(__file__).resolve().parent
engine = next(
    r
    for r in json.loads((base / "results/machine_examples.json").read_text())
    if r["unit"] == 56
)
parts = [
    """<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="212" viewBox="0 0 1000 212" role="img" aria-labelledby="title desc">
<title id="title">How long can engine 056 wait?</title>
<desc id="desc">Probability of simulated failure at seven deadlines using a distributional random forest.</desc>
<rect width="1000" height="212" rx="12" fill="#123045"/>
<g font-family="Arial, sans-serif" fill="white">
<text x="30" y="43" font-weight="bold" font-size="26">Can engine 056 wait ten cycles?</text>
<text x="966" y="42" text-anchor="end" font-size="16" fill="#b9e9e0">FD001  /  CYCLE 136</text>
<text x="30" y="73" font-size="17" fill="#daebf4">Chance of failure by each deadline  ·  Distributional random forest</text>"""
]
for i, (d, c) in enumerate(
    zip(
        (2, 5, 10, 15, 20, 25, 30),
        ("ebf4f8", "f8edca", "ffcb7c", "ed9950", "bc592f", "9c3d29", "8c3029"),
    )
):
    x = 30 + i * 135
    v = engine["distRF_p" + str(d)]
    shade = "white" if i > 3 else "#123045"
    parts.append(
        f'<g text-anchor="middle"><text x="{x + 65}" y="108" font-size="16">+{d} cycles</text><rect x="{x}" y="119" width="130" height="60" rx="4" fill="#{c}"/><text x="{x + 65}" y="159" font-size="27" font-weight="bold" fill="{shade}">{v:.1%}</text></g>'
    )
parts.append("</g></svg>")
(base / "engine-056.svg").write_text("\n".join(parts) + "\n")
