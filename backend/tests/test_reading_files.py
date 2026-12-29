"""
Files as clients send them: made on Windows, in Hindi, by a phone, cut off
half-way, protected, or built to do harm. Each is read right or refused in
words, and none of them may take the server down.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
import zipfile

import pandas as pd
import pytest
from PIL import Image

from app.ai import gemini_client
from app.ai.replies import CutOff, NoModelAvailable
from app.config import config
from app.engines.data_loader import load_file
from app.rag import extractors, pdf_text
from app.services import table_extractor
from app.services.upload_guard import MAX_PIXELS, UploadRejected, check
from app.services.uploads import FileShim


def _load(name: str, data: bytes):
    return load_file(FileShim(name, data))


def _words(name: str, data: bytes, notes=None) -> str:
    return "\n".join(p["text"] for p in extractors.extract(name, data, notes))


def _pdf(pages: list[str]) -> bytes:
    """A PDF with one line of text on each page ("" for a page without)."""
    from reportlab.pdfgen.canvas import Canvas
    buf = io.BytesIO()
    c = Canvas(buf)
    for text in pages:
        if text:
            c.drawString(72, 720, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def _docx(*blocks) -> bytes:
    """A Word file: a string is a paragraph, a list of rows a table."""
    import docx
    d = docx.Document()
    for b in blocks:
        if isinstance(b, str):
            d.add_paragraph(b)
        else:
            t = d.add_table(rows=len(b), cols=len(b[0]))
            for i, row in enumerate(b):
                for j, cell in enumerate(row):
                    t.cell(i, j).text = cell
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ── encodings and separators ──────────────────────────────

HINDI = "शहर\tबिक्री\nपुणे\t10\nदिल्ली\t20\nमुंबई\t30\n"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
def test_a_hindi_table_exported_from_excel_is_read(encoding):
    """Excel's "Unicode Text" is UTF-16. It loaded without an error as other
    characters, and lost the rows it could make nothing of."""
    r = _load("export.csv", HINDI.encode(encoding))
    assert r.success and list(r.df.columns) == ["शहर", "बिक्री"]
    assert r.df["शहर"].tolist() == ["पुणे", "दिल्ली", "मुंबई"]
    assert r.df["बिक्री"].sum() == 60


def test_the_same_table_goes_through_the_upload(client):
    r = client.post("/api/datasets/upload",
                    files={"file": ("export.txt", HINDI.encode("utf-16"), "text/plain")})
    assert r.status_code == 200, r.text
    assert r.json()["preview"]["records"][0] == {"शहर": "पुणे", "बिक्री": 10}
    client.delete("/api/datasets/" + r.json()["meta"]["dataset_id"])


@pytest.mark.parametrize("data, columns, rows", [
    ('[{"a": 1, "b": {"c": 2}}, {"a": 3, "b": {"c": 4}}]', ["a", "b.c"], 2),
    ('{"region": ["N", "S"], "sales": [1, 2]}', ["region", "sales"], 2),
    # as pandas writes a table
    ('{"region": {"0": "N", "1": "S"}, "sales": {"0": 1, "1": 2}}', ["region", "sales"], 2),
    # a name for each row
    ('{"INV-1": {"amount": 5}, "INV-2": {"amount": 7}}', ["key", "amount"], 2),
    # what a web service answers
    ('{"status": "ok", "orders": [{"id": 1}, {"id": 2}, {"id": 3}]}', ["id"], 3),
    # one object per line, as logs and databases export
    ('{"a": 1}\n{"a": 2}\n\n{"a": 3}\n', ["a"], 3),
    ('{"id": 1, "city": "Pune"}', ["id", "city"], 1),
])
def test_json_in_the_forms_people_have_it(data, columns, rows):
    r = _load("d.json", data.encode())
    assert r.success, r.error
    assert list(r.df.columns) == columns and len(r.df) == rows


def test_json_that_is_no_table_says_why():
    assert "not valid JSON" in _load("d.json", b'{"a": 1,').error
    assert "single value" in _load("d.json", b"5").error


def test_half_an_emoji_in_a_file_is_replaced_not_an_error(client):
    """Cut by a program that counts in 16-bit units, it cannot be written
    as UTF-8, so the file was accepted and every later step failed."""
    body = '[{"name \\ud83d": "x\\u0000y", "n": 1}, {"name \\ud83d": "ok", "n": 2}]'
    r = client.post("/api/datasets/upload",
                    files={"file": ("d.json", body.encode(), "application/json")})
    assert r.status_code == 200, r.text
    assert r.json()["preview"]["records"][0] == {"name \ufffd": "x\ufffdy", "n": 1}
    ds = r.json()["meta"]["dataset_id"]
    assert client.get(f"/api/datasets/{ds}/profile").status_code == 200
    client.delete(f"/api/datasets/{ds}")


# ── documents ─────────────────────────────────────────────

def test_documents_from_windows_keep_their_letters():
    assert _words("n.txt", "Prix: 20 €, café".encode("cp1252")) == "Prix: 20 €, café"
    assert _words("n.txt", "वापसी 14 दिन".encode("utf-16")) == "वापसी 14 दिन"


def test_a_table_in_a_knowledge_base_is_read_like_a_dataset():
    """Semicolons, Windows letters and Excel: the knowledge base read a file
    as one column where the dataset page read it right."""
    text = _words("p.csv", "Stadt;Umsatz\nMünchen;10\nKöln;20\n".encode("cp1252"))
    assert "Row 1: Stadt = München; Umsatz = 10" in text
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        pd.DataFrame({"city": ["Pune"], "sales": [5]}).to_excel(w, sheet_name="North", index=False)
        pd.DataFrame({"item": ["Pen"], "price": [9]}).to_excel(w, sheet_name="Prices", index=False)
    parts = extractors.extract("book.xlsx", buf.getvalue())
    assert [p["locator"] for p in parts] == ["sheet North", "sheet Prices"]
    assert "item = Pen; price = 9" in parts[1]["text"]


def test_a_long_table_says_that_it_was_not_read_whole(monkeypatch):
    monkeypatch.setattr(extractors, "_MAX_TABLE_CHARS", 2000)
    notes = []
    text = _words("p.csv", ("a,b\n" + "1,2\n" * 5000).encode(), notes)
    assert len(text) < 3000
    assert len(notes) == 1 and "of 5,000 rows can be searched" in notes[0]


def test_a_word_file_is_read_in_its_own_order():
    """Every table used to be moved to the end, away from the heading that
    says what it is."""
    text = _words("d.docx", _docx("Fees", [["Plan", "Price"], ["Basic", "199"]], "Refunds"))
    assert text.split("\n") == ["Fees", "Plan | Price", "Basic | 199", "Refunds"]


def test_a_merged_cell_is_read_once():
    import docx
    d = docx.Document()
    t = d.add_table(rows=1, cols=3)
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Total"
    t.cell(0, 2).text = "90"
    buf = io.BytesIO()
    d.save(buf)
    assert _words("d.docx", buf.getvalue()) == "Total | 90"


def _zip(**members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name.replace("__", "/"), data)
    return buf.getvalue()


@pytest.mark.parametrize("name, data, words", [
    ("d.docx", b"just text", "not a Word document"),
    ("d.docx", _zip(a="b"), "not a Word document"),
    ("d.docx", _docx("x" * 999)[:-300], "damaged"),
    ("d.docx", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 600, "password-protected"),
    ("d.docx", _zip(**{"[Content_Types].xml": "", "word__document.xml": b"\0" * 120 * 2 ** 20}),
     "compression bomb"),
    ("d.docx", _zip(**{"[Content_Types].xml": "", "word__document.xml": "",
                       "word__vbaProject.bin": "x"}), "macros"),
    ("d.pdf", b"hello", "not a PDF"),
    ("d.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 32, "damaged"),
    ("d.png", b"<svg xmlns='http://www.w3.org/2000/svg'/>", "PNG"),
])
def test_what_a_file_is_not_is_said_before_it_is_opened(name, data, words):
    with pytest.raises(UploadRejected, match=words):
        check(name, data)


# ── PDFs ──────────────────────────────────────────────────

def test_pdfs_read_at_the_same_moment_do_not_end_the_server():
    """PDFium allows one thread. Two clients uploading at once ended the
    whole server, for everyone (a segmentation fault, three runs of three)."""
    files = {f"f{i}.pdf": (_pdf([f"file {i} page {p}" for p in range(20)]), i) for i in range(4)}
    wrong = []

    def read():
        for _ in range(2):
            for name, (data, i) in files.items():
                got = extractors.extract(name, data)
                if [p["text"] for p in got] != [f"file {i} page {p}" for p in range(20)] \
                        or got[2]["locator"] != "page 3":
                    wrong.append(name)
    threads = [threading.Thread(target=read) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert wrong == [] and not any(t.is_alive() for t in threads)


def _protected() -> bytes:
    from reportlab.lib.pdfencrypt import StandardEncryption
    from reportlab.pdfgen.canvas import Canvas
    buf = io.BytesIO()
    c = Canvas(buf, encrypt=StandardEncryption("secret"))
    c.drawString(72, 720, "hidden")
    c.save()
    return buf.getvalue()


def test_a_pdf_that_cannot_be_read_says_why():
    for data, words in ((_protected(), "protected with a password"),
                        (_pdf(["text"])[:200], "damaged"), (_pdf(["", ""]), "holds no text")):
        with pytest.raises(ValueError, match=words):
            extractors.extract("d.pdf", data)


def test_a_pdf_with_scanned_pages_says_which_part_was_read():
    notes = []
    assert _words("d.pdf", _pdf(["Refunds take 14 days", "", ""]), notes) == "Refunds take 14 days"
    assert notes == ["2 of 3 pages hold no text (they are blank, or pictures as from a scanner) "
                     "and cannot be searched."]


def test_a_reader_that_crashes_or_hangs_is_the_files_problem(monkeypatch):
    monkeypatch.setattr(pdf_text, "_PROGRAM",
                        [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"])
    with pytest.raises(ValueError, match="damaged"):
        pdf_text.pages_of(b"%PDF")
    monkeypatch.setattr(pdf_text, "_PROGRAM", [sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(pdf_text, "TIMEOUT_SEC", 1)
    with pytest.raises(ValueError, match="too long"):
        pdf_text.pages_of(b"%PDF")


def test_the_reader_is_not_given_the_servers_keys(monkeypatch):
    for name in ("APP_ADMIN_KEY", "GROQ_API_KEY", "DATABASE_URL", "RAZORPAY_KEY_SECRET"):
        monkeypatch.setenv(name, "secret-value")
    monkeypatch.setattr(pdf_text, "_PROGRAM", [
        sys.executable, "-c",
        "import json, os, sys; sys.stdout.write(json.dumps({'pages': list(os.environ)}))"])
    names = pdf_text.pages_of(b"%PDF")
    assert "PATH" in names and not {"APP_ADMIN_KEY", "GROQ_API_KEY", "DATABASE_URL",
                                    "RAZORPAY_KEY_SECRET"} & set(names)


def test_a_knowledge_base_answers_in_words_for_every_kind_of_file(client):
    kb = client.post("/api/rag/kb", json={"name": "docs"}).json()["kb_id"]

    def send(name, data):
        return client.post(f"/api/rag/kb/{kb}/files", files={"file": (name, data)})
    ok = send("terms.pdf", _pdf(["Refunds take 14 days", ""]))
    assert ok.status_code == 200 and ok.json()["notes"][0].startswith("1 of 2 pages")
    for name, data, words in (("d.pdf", _protected(), "password"), ("d.docx", b"x", "Word"),
                              ("d.xyz", b"x", "cannot be read here"), ("noext", b"x", "Upload a PDF")):
        r = send(name, data)
        assert r.status_code == 422 and words in r.json()["detail"], r.text
    r = send("photo.png", _picture("PNG"))
    assert r.status_code == 503 and "not switched on" in r.json()["detail"]
    client.delete(f"/api/rag/kb/{kb}")


def test_the_page_offers_every_kind_of_file_that_is_read():
    page = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "src", "pages",
                        "RagPage.tsx")
    if not os.path.exists(page):
        pytest.skip("no frontend sources here")
    offered = re.search(r"const READABLE =\s*'([^']+)'", open(page, encoding="utf-8").read())
    assert set(offered.group(1).split(",")) == {".pdf", ".docx"} | set().union(
        extractors.TEXT_EXTS, extractors.TABLE_EXTS, extractors.IMAGE_EXTS, extractors.VIDEO_EXTS)


# ── pictures ──────────────────────────────────────────────

def _picture(kind="PNG", size=(40, 30), mode="RGB", color="white", **save) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, kind, **save)
    return buf.getvalue()


def test_a_small_file_with_an_enormous_picture_is_refused():
    data = _picture(size=(13_000, 13_000), mode="1", color=1)
    assert len(data) < 200_000
    with pytest.raises(UploadRejected, match="megapixels"):
        check("d.png", data)
    side = int(MAX_PIXELS ** 0.5)
    check("d.png", _picture(size=(side, side), mode="1", color=1))


def test_a_picture_named_after_another_kind_is_still_a_picture():
    check("scan.jpg", _picture("PNG"))
    check("scan.png", _picture("WEBP"))


def test_a_phone_photo_is_turned_the_right_way_up():
    """The camera stores what its sensor saw and notes the turn beside it.
    The note was lost on the way, so tables arrived lying on their side."""
    img = Image.new("RGB", (80, 40), "white")
    img.paste("black", (0, 0, 10, 40))                  # what the sensor saw: a bar at the left
    exif = Image.Exif()
    exif[0x0112] = 6                                    # "turn a quarter clockwise"
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif, quality=95)
    up = gemini_client.photo(buf.getvalue())
    assert up.size == (40, 80)
    assert up.getpixel((20, 3))[0] < 60 and up.getpixel((20, 70))[0] > 200


def test_pictures_are_sent_no_larger_than_they_are_looked_at():
    big = gemini_client.photo(_picture("JPEG", size=(9000, 3000)))
    assert max(big.size) <= gemini_client.MAX_SIDE and big.size[0] > 2.9 * big.size[1]
    part = gemini_client._picture_part(big)
    assert part.inline_data.mime_type == "image/jpeg"
    with pytest.raises(ValueError, match="damaged"):
        gemini_client.photo(_picture()[:40])


@pytest.mark.parametrize("mode, color, expected", [
    ("RGBA", (0, 0, 0, 0), 255),                        # see-through: paper, not black
    ("LA", (0, 0), 255),
    ("I;16", 65535, 255),
    ("I;16", 30000, 117),
    ("1", 0, 0),
    ("CMYK", (0, 0, 0, 0), 255),
])
def test_every_kind_of_picture_is_sent_as_it_looks(mode, color, expected):
    kind = "TIFF" if mode == "CMYK" else "PNG"
    part = gemini_client._picture_part(gemini_client.photo(_picture(kind, mode=mode, color=color)))
    sent = Image.open(io.BytesIO(part.inline_data.data)).convert("L")
    assert abs(sent.getpixel((5, 5)) - expected) <= 2


def test_a_drawing_stays_sharp_and_a_photo_stays_small():
    assert gemini_client._picture_part(gemini_client.photo(_picture("PNG"))
                                       ).inline_data.mime_type == "image/png"
    noise = Image.effect_noise((2600, 2600), 90).convert("RGB")
    buf = io.BytesIO()
    noise.save(buf, "PNG")
    part = gemini_client._picture_part(gemini_client.photo(buf.getvalue()))
    assert part.inline_data.mime_type == "image/jpeg"
    assert len(part.inline_data.data) < len(buf.getvalue())


# ── tables in pictures ────────────────────────────────────

def _found(columns, *rows) -> str:
    return json.dumps({"found": True, "columns": columns, "rows": list(rows)})


@pytest.fixture
def model(monkeypatch):
    """The picture model, answering `model.answer` (or raising it)."""
    class Model:
        def __init__(self):
            self.answer = _found(["city", "sales"], ["Pune", "10"], ["Agra", "20"])
            self.asked = []

        def generate(self, contents, **kw):
            self.asked.append(kw)
            answer = self.answer.pop(0) if isinstance(self.answer, list) else self.answer
            if isinstance(answer, Exception):
                raise answer
            return answer
    m = Model()
    monkeypatch.setattr(config, "gemini_api_key", "k")
    monkeypatch.setattr(gemini_client, "generate_text", m.generate)
    return m


def test_a_long_table_in_a_picture_has_room_to_be_read(model):
    """At 2,048 tokens anything over some 35 rows came back unfinished, and
    the client was told the picture was unreadable."""
    df, _ = table_extractor.extract_table_from_image("t.png", _picture())
    assert df["sales"].tolist() == [10, 20] and model.asked[0]["max_output_tokens"] >= 32_000


def test_what_went_wrong_with_a_picture_is_told_apart(model):
    def error(answer):
        model.answer = answer
        with pytest.raises(Exception) as e:
            table_extractor.extract_table_from_image("t.png", _picture())
        return type(e.value), str(e.value)
    kind, text = error(CutOff("limit"))
    assert kind is table_extractor.ExtractionError and "several pictures" in text
    kind, text = error(RuntimeError("403 key org_9 leaked"))
    assert kind is NoModelAvailable and "did not answer" in text and "org_9" not in text


def test_picture_answers_reach_the_page_as_they_should(client, model):
    def send():
        return client.post("/api/datasets/extract-from-image",
                           files={"file": ("t.png", _picture(), "image/png")})
    r = send()
    assert r.status_code == 200, r.text
    client.delete("/api/datasets/" + r.json()["meta"]["dataset_id"])
    model.answer = RuntimeError("quota")
    assert send().status_code == 503
    model.answer = CutOff("limit")
    assert send().status_code == 422


def test_a_video_read_in_part_says_so(model, monkeypatch):
    from app.services import video_frames
    monkeypatch.setattr(video_frames, "extract_table_frames_with_budget",
                        lambda path: ([_picture()] * 4, 0))

    def read():
        return table_extractor.extract_table_from_video("v.mp4", b"x", ".mp4")
    page = [_found(["n"], [str(i)], [str(i + 1)]) for i in range(1, 5)]
    # One frame the model could not make out, one it did not answer for.
    model.answer = [page[0], '{"found": false}', RuntimeError("busy"), page[3]]
    df, warnings = read()
    assert df["n"].tolist() == [1, 2, 4, 5]
    assert warnings == ["No table could be read in 2 of 4 video frames, so rows visible only in "
                        "those frames are missing."]
    # No time left after the first frame.
    monkeypatch.setattr(table_extractor, "_FRAME_SEC", 10 ** 6)
    monkeypatch.setattr(table_extractor, "_VIDEO_SEC", 10 ** 6 + 0.05)
    slow = model.generate
    monkeypatch.setattr(gemini_client, "generate_text",
                        lambda *a, **k: time.sleep(0.1) or slow(*a, **k))
    model.answer = [page[0]]
    df, warnings = read()
    assert df["n"].tolist() == [1, 2] and "1 were used and 3 more were not looked at" in warnings[0]


def test_a_video_the_model_never_answered_for_is_not_called_unreadable(model, monkeypatch):
    from app.services import video_frames
    monkeypatch.setattr(video_frames, "extract_table_frames_with_budget",
                        lambda path: ([_picture()] * 2, 0))
    model.answer = RuntimeError("down")
    with pytest.raises(NoModelAvailable):
        table_extractor.extract_table_from_video("v.mp4", b"x", ".mp4")


def test_a_table_text_is_cleaned(model):
    model.answer = _found(["ci\x00ty"], ["P\ud83dune"])
    df, _ = table_extractor.extract_table_from_image("t.png", _picture())
    assert list(df.columns) == ["ci\ufffdty"] and df.iloc[0, 0] == "P\ufffdune"


def test_nothing_is_left_on_the_disk_by_a_video(model, monkeypatch, tmp_path):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(gemini_client, "upload_file",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    with pytest.raises(NoModelAvailable):
        extractors.extract("v.mp4", b"\0\0\0\x18ftypmp42" + b"\0" * 64)
    assert os.listdir(tmp_path) == []
