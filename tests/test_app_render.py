from captionscope.app.render import PANELS, bar_width, captions_html, results_html


def test_bar_width_clamped():
    assert bar_width(0.0) == 4
    assert bar_width(0.15) == 4
    assert bar_width(0.35) == 100
    assert bar_width(0.9) == 100
    assert 4 < bar_width(0.25) < 100


def test_results_html_escapes_and_orders_panels():
    res = {"hybrid": [("<script>", 0.3)], "blip_tfidf": [("dog", 0.25), ("cat", 0.2)]}
    html = results_html(res, top_k=10)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert html.index("Hybrid") < html.index("BLIP + TF-IDF")
    assert "Only 2 usable words" in html
    assert html.count('class="cs-panel') == len(PANELS)
    assert "cs-featured" in html


def test_captions_html():
    t = {"blip": 0.2, "florence_od": 1.0, "florence_caption": 1.0, "clip_image": 0.01}
    html = captions_html("a <b>dog</b>", "A dog.", t, "CPU")
    assert "&lt;b&gt;dog&lt;/b&gt;" in html and "Took 2.2 s" in html
