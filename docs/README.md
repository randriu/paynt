# Website

The website is made from the notebooks in [examples](../examples): Sphinx runs them and writes their outputs into the pages. Its start page is
[examples/index.md](../examples/index.md), which also has the list of the pages. To build it, install PAYNT and Graphviz, then run in the root of the repository:

    pip install -r docs/requirements.txt
    PYTHONPATH=$PWD sphinx-build -c docs -j 4 examples build/site

and open `build/site/index.html`. With `PYTHONPATH`, the notebooks use the PAYNT of the repository rather than the installed copy, which may be older. On GitHub, [pages.yml](../.github/workflows/pages.yml) does this after every push to master.
