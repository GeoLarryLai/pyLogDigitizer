import numpy as np
from pylogdigitizer.curve_tracing import ink_path_lines


def _T(null_rows=()):
    n = 20
    rows = np.arange(n) + 100.5            # row0 = 100, one sample per pixel row
    x = np.full(n, 5.5)
    nul = np.zeros(n, bool); nul[list(null_rows)] = True
    x[nul] = np.nan
    r = np.arange(n, dtype=float)
    return dict(rows=rows, row0=100, x=x, null=nul,
                ink_path=[dict(r=r, t=r, x=np.full(n, 5.5), backup=False)])


def test_path_drawn_as_one_line():
    L = ink_path_lines(_T(), simplify=0)
    assert len(L) == 1 and L[0]["src"] == "path" and not L[0]["backup"]
    assert L[0]["rows"][0] == 100.5 and L[0]["rows"][-1] == 119.5


def test_null_rows_break_the_line():
    L = ink_path_lines(_T(null_rows=range(8, 12)), simplify=0)
    assert len(L) == 2
    assert L[0]["rows"].max() < 108.5 and L[1]["rows"].min() > 111.5


def test_edited_rows_fall_back_to_row_values():
    T = _T(); T["x"] = T["x"].copy(); T["x"][5:10] = 12.0      # a pin moved these rows off the path
    L = ink_path_lines(T, simplify=0)
    src = sorted(l["src"] for l in L)
    assert src.count("rows") == 1 and src.count("path") == 2
    rl = next(l for l in L if l["src"] == "rows")
    assert np.allclose(rl["x"], 12.0)
