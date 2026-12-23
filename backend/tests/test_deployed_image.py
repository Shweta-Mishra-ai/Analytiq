"""
What the image has to hold for the product to be the one that was tested.

The tests run in a checkout, which has every folder and every development
package. The image has what the Dockerfile copies and requirements.txt
names. It had no fonts and no database drivers, and nothing said so.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def copied():
    """Folders under backend/ the image receives, and where they land."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    return dict(re.findall(r"^COPY backend/(\w+) \./(\w+)$", text, re.M))


def test_the_image_has_the_typefaces_beside_the_app(copied):
    from app.engines.pdf import theme
    assert copied.get("app") == "app"
    assert copied.get("assets") == "assets"
    fonts = ROOT / "backend" / "assets" / "fonts"
    assert Path(theme.__file__).resolve().parents[3] == ROOT / "backend"
    for face in ("Carlito-Regular", "Carlito-Bold", "Caladea-Bold"):
        assert (fonts / (face + ".ttf")).is_file()


@pytest.mark.parametrize("package", ["psycopg", "pymysql", "sqlalchemy"])
def test_the_databases_on_the_import_page_can_be_read(package):
    needed = (ROOT / "backend" / "requirements.txt").read_text()
    assert re.search(r"^{}\b".format(package), needed, re.M | re.I)


def test_a_customer_is_not_told_to_install_anything(monkeypatch):
    from types import SimpleNamespace

    from app.config import config
    from app.services import warehouse
    read = SimpleNamespace(drivername="snowflake")
    said = warehouse._missing_driver_message(read, ImportError("x"))
    assert "pip install" in said
    monkeypatch.setattr(type(config), "is_metered", property(lambda s: True))
    said = warehouse._missing_driver_message(read, ImportError("x"))
    assert "pip" not in said and "Snowflake" in said and "CSV" in said
