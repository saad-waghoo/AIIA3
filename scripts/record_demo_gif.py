"""Record docs/demo.gif (and still screenshots) from a running demo.

    python -m captionscope.app.demo            # in another terminal (or any URL)
    pip install playwright                     # dev-only tool, uses your installed Chrome
    python scripts/record_demo_gif.py --url http://127.0.0.1:7860

Drives the real page in headless Chrome: landing page -> "Try it with a photo"
-> an example photo -> "Find keywords" -> results, taking a screenshot at each
step and assembling them into an animated GIF with Pillow (no ffmpeg needed).
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def shot(page, frames, ms, clip_to_viewport=True):
    frames.append((Image.open(BytesIO(page.screenshot(full_page=not clip_to_viewport))).convert("RGB"), ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    ap.add_argument("--example", type=int, default=3, help="which example photo to click (0-3)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--gif-width", type=int, default=960)
    ap.add_argument("--scheme", choices=["light", "dark"], default="light")
    ap.add_argument("--with-landing", action="store_true", help="start the GIF on the landing page")
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[Image.Image, int]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": args.width, "height": args.height},
                                color_scheme=args.scheme, device_scale_factor=1)
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_selector("button.cs-cta")
        page.wait_for_timeout(900)                       # fonts + bar animation
        if args.with_landing:
            shot(page, frames, 2600)
        page.screenshot(path=str(out.with_name("landing.png")))

        page.click("button.cs-cta")
        page.wait_for_selector(".cs-intro", state="visible")
        page.wait_for_timeout(500)
        shot(page, frames, 1800)

        page.locator(".gallery-item").nth(args.example).click()
        page.wait_for_timeout(1200)
        shot(page, frames, 1500)

        page.click("button.cs-find")
        page.wait_for_timeout(500)
        shot(page, frames, 900)
        page.wait_for_selector(".cs-grid", timeout=300_000)
        page.wait_for_timeout(900)                       # let the score bars finish growing

        page.locator(".cs-captions").scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -80)")
        page.wait_for_timeout(300)
        shot(page, frames, 1800)

        page.locator(".cs-results-title").evaluate("el => el.scrollIntoView({block: 'start'})")
        page.evaluate("window.scrollBy(0, -16)")
        page.wait_for_timeout(400)
        shot(page, frames, 4200)
        page.screenshot(path=str(out.with_name("results.png")))
        browser.close()

    # assemble GIF: shared adaptive palette keeps the file small and colours stable
    w = args.gif_width
    scaled = [(im.resize((w, round(im.height * w / im.width)), Image.LANCZOS), ms) for im, ms in frames]
    palette_src = Image.new("RGB", (w, sum(im.height for im, _ in scaled)))
    y = 0
    for im, _ in scaled:
        palette_src.paste(im, (0, y))
        y += im.height
    pal = palette_src.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    gif = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im, _ in scaled]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=[ms for _, ms in scaled],
                loop=0, optimize=True, disposal=1)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(gif)} frames) and landing.png / results.png")


if __name__ == "__main__":
    main()
