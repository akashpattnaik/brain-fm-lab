from matplotlib.colors import to_rgb
import matplotlib.pyplot as plt
from brainfm.eval.figures import style


def test_labels_fall_back_to_the_name():
    assert style.label("spikes") == "Spike rate"
    assert style.label("new_method") == "new_method"


def test_save_writes_the_file_and_closes_the_figure(tmp_path):
    figure = plt.figure()
    path = style.save(figure, tmp_path / "a" / "f.png")
    assert path.stat().st_size > 0
    assert figure.number not in plt.get_fignums()


def luminance(colour):
    rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(colour)]
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def contrast(a, b):
    light, dark = sorted((luminance(a), luminance(b)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_colours_are_high_contrast_and_separable_without_hue():
    for colour in (style.ACCENT, style.OTHER, style.MUTED, style.INK):
        assert contrast(colour, style.SURFACE) >= 3
    assert contrast(style.ACCENT, style.OTHER) >= 2
    ramp = [luminance(style.SCORES(x)) for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert ramp == sorted(ramp, reverse=True)


def test_inline_names_are_one_line_and_keep_proper_nouns():
    assert style.inline("model") == "Universal Brain Model biomarker"
    assert style.inline("conventional") == "combined baseline"
