import pytest

from paynt.parser.project import find_files
from paynt.utils.error_handling import InvalidInputError


@pytest.mark.parametrize(
    ("files", "model", "properties"),
    [
        (["sketch.templ", "sketch.props", "other.prism", "other.props"], "sketch.templ", "sketch.props"),
        (["maze.prism", "maze.props", "easy.props"], "maze.prism", "maze.props"),
        (["model.drn", "goal.props", "state-valuations.json"], "model.drn", "goal.props"),
        (["maze.prism", "maze.props", "sketch.props"], "maze.prism", "sketch.props"),
        # no properties file: that of a Cassandra model is optional
        (["model.pomdp"], "model.pomdp", "sketch.props"),
        (["sketch.templ", "easy.props", "hard.props"], "sketch.templ", "sketch.props"),
    ],
)
def test_the_files_of_a_folder(tmp_path, files, model, properties):
    for file in files:
        (tmp_path / file).touch()
    assert find_files(str(tmp_path)) == (str(tmp_path / model), str(tmp_path / properties))
    assert find_files(str(tmp_path / model)) == (str(tmp_path / model), str(tmp_path / properties))


def test_given_names_are_taken(tmp_path):
    for file in ["sketch.templ", "sketch.props", "a.prism", "a.props"]:
        (tmp_path / file).touch()
    assert find_files(str(tmp_path), "a.prism", "b.props") == (str(tmp_path / "a.prism"), str(tmp_path / "b.props"))


def test_a_folder_with_several_models_or_none_is_refused(tmp_path):
    with pytest.raises(InvalidInputError, match="has no model file"):
        find_files(str(tmp_path))
    for file in ["a.prism", "b.prism"]:
        (tmp_path / file).touch()
    with pytest.raises(InvalidInputError, match="several models, give the name of one: a.prism, b.prism"):
        find_files(str(tmp_path))
