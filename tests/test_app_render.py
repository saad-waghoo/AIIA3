from captionscope.app.render import (
    Panel,
    bar_width,
    captions_html,
    clip_rows,
    confidence_rows,
    results_html,
)


def test_bar_width_clamped():
    assert bar_width(0.0) == 4
    assert bar_width(0.15) == 4
    assert bar_width(0.35) == 100
    assert bar_width(0.9) == 100
    assert 4 < bar_width(0.25) < 100


def test_results_html_escapes_orders_and_tags():
    panels = [
        Panel("Main", "how", confidence_rows([("<script>", 0.8, ["captioner", "vlm_objects"])]), featured=True),
        Panel("BLIP + TF-IDF", "how", clip_rows([("dog", 0.25), ("cat", 0.2)]), note="Only 2 usable words."),
        Panel("Florence-2", "how", [], note="Skipped in fast mode."),
    ]
    html = results_html(panels)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert html.index("<h3>Main") < html.index("<h3>BLIP + TF-IDF") < html.index("<h3>Florence-2")
    assert "80%" in html and "<b>Florence-2</b>" in html and "<b>BLIP</b>" in html
    assert "Only 2 usable words." in html and "Skipped in fast mode." in html
    assert html.count('class="cs-panel') == 3 and html.count("cs-featured") == 1


def test_captions_html():
    t = {"blip": 0.2, "florence_od": 1.0, "florence_caption": 1.0, "clip_image": 0.01}
    html = captions_html("a <b>dog</b>", "A dog.", t, "CPU")
    assert "&lt;b&gt;dog&lt;/b&gt;" in html and "Took 2.2 s" in html and "Florence-2 2.0 s" in html
    fast = captions_html("a dog", None, {"blip": 0.2, "clip_image": 0.01}, "CPU")
    assert "Florence" not in fast
