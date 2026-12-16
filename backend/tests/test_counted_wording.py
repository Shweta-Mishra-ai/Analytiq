"""
Counts are written the way a person writes them: "1 column holds a single
value", "2 columns hold a single value", never "1 column(s) hold".
"""
import pandas as pd

from app.services.wording import agree, count


def test_count_and_agree():
    assert count(1, "row") == "1 row"
    assert count(3, "row") == "3 rows"
    assert count(1234, "row") == "1,234 rows"
    assert count(2, "category", "categories") == "2 categories"
    assert agree(1, "has", "have") == "has"
    assert agree(0, "has", "have") == "have"
    assert agree(1.5, "is", "are") == "are"


def test_one_constant_column_is_written_in_the_singular():
    from app.engines.data_profiler import profile_dataset
    from app.engines.readiness import assess_readiness
    df = pd.DataFrame({"units": range(30), "country": ["IN"] * 30})
    recs = " ".join(profile_dataset(df).recommendations)
    assert "1 column holds a single value (country) and adds nothing" in recs
    issue = next(i for i in assess_readiness(df).issues if "single value" in i.issue)
    assert issue.issue == "1 column holds a single value"
    assert issue.consequence.startswith("It cannot explain")
    assert issue.fix.startswith("Drop it,")


def test_two_constant_columns_are_written_in_the_plural():
    from app.engines.data_profiler import profile_dataset
    from app.engines.readiness import assess_readiness
    df = pd.DataFrame({"units": range(30), "country": ["IN"] * 30, "currency": ["INR"] * 30})
    recs = " ".join(profile_dataset(df).recommendations)
    assert "2 columns hold a single value (country, currency) and add nothing" in recs
    issue = next(i for i in assess_readiness(df).issues if "single value" in i.issue)
    assert issue.issue == "2 columns hold a single value"
    assert issue.consequence.startswith("They cannot explain")
    assert issue.fix.startswith("Drop them,")


def test_no_message_counts_with_a_bracketed_s():
    """No string a reader sees, in the code that writes report, cleaning and
    upload messages, counts with "(s)". Docstrings and developer logs are
    not read by a client and are left alone."""
    import ast
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1] / "app"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = set()
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)):
                skip.add(id(body[0].value))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ("logger", "logging", "log")):
                skip.update(id(sub) for sub in ast.walk(node))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and id(node) not in skip and re.search(r"[A-Za-z]\(s\)", node.value)):
                offenders.append("{}:{}: {}".format(path.relative_to(root), node.lineno,
                                                    node.value.strip()[:70]))
    assert not offenders, "\n".join(offenders)
