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
