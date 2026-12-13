"""Offline test helpers: no Ollama server, no embedding-model download, no Streamlit server.

* ChatOllama is replaced by a fake chat model that records every prompt it receives.
* The MiniLM embeddings are replaced by langchain-core's DeterministicFakeEmbedding.
* Streamlit is replaced by a small recorder that runs app.py like one script rerun.
* PDFs are written by a minimal PDF writer, so the real PyPDF loader and text splitter run.
"""
from __future__ import annotations

import contextlib
import os
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

import rag_engine  # noqa: E402
import vector_store  # noqa: E402

SAMPLE_PDFS = {
    "solar_report.pdf": [
        "Solar Report. The photovoltaic plant in Testville produced 42 GWh in 2024. "
        "Panel efficiency reached 21 percent after the inverter upgrade.",
        "Maintenance. Cleaning the panels twice a year increased the yield by 3 percent. "
        "The next upgrade is planned for 2026.",
    ],
    "wind_report.pdf": [
        "Wind Report. The offshore wind farm Northsea Alpha has 80 turbines with 8 MW each. "
        "Capacity factor was 45 percent in 2024.",
    ],
}


def write_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal text PDF (Helvetica, one text block per page)."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        words, lines, line = text.split(), [], ""
        for w in words:
            if line and len(line) + len(w) > 70:
                lines.append(line)
                line = ""
            line += ("" if not line else " ") + w
        lines.append(line)
        body = "BT /F1 11 Tf 14 TL 50 800 Td " + " ".join(f"({esc(l)}) Tj T*" for l in lines) + " ET"
        data = body.encode("latin-1")
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for k, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % k + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(out)


def write_sample_pdfs(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, pages in SAMPLE_PDFS.items():
        write_pdf(directory / name, pages)


def make_fake_chat_model(log: list):
    """Return a ChatOllama stand-in class that appends {"init": kwargs} / {"call": messages} to `log`."""

    class FakeChatOllama(BaseChatModel):
        init_kwargs: dict = {}

        def __init__(self, **kwargs):
            super().__init__(init_kwargs=dict(kwargs))
            log.append({"init": dict(kwargs)})

        @property
        def _llm_type(self) -> str:
            return "fake-ollama"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            n = sum(1 for entry in log if "call" in entry)
            log.append({"call": [(m.type, m.content) for m in messages]})
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"answer-{n}"))])

    return FakeChatOllama


def clear_chroma_cache() -> None:
    """Chroma caches one client system per persist path ("./db"); tests switch cwd, so reset it."""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
    except ImportError:  # older chromadb
        return
    SharedSystemClient.clear_system_cache()


class SessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setattr__(self, key, value):
        self[key] = value


class StopScript(Exception):
    """Raised by the fake st.stop(), like Streamlit's own StopException."""


class FakeStreamlit(types.ModuleType):
    """Records the Streamlit calls app.py makes; widgets return scripted values."""

    def __init__(self):
        super().__init__("streamlit")
        self.session_state = SessionState()
        self.log: list = []
        self.button_value = False
        self.chat_value = None

    def _ctx(self, kind, *args):
        @contextlib.contextmanager
        def cm():
            self.log.append((kind, *args))
            yield
            self.log.append((kind + ":end",))
        return cm()

    def set_page_config(self, **kwargs):
        self.log.append(("set_page_config", kwargs))

    def title(self, text):
        self.log.append(("title", text))

    def write(self, text):
        self.log.append(("write", text))

    def markdown(self, text):
        self.log.append(("markdown", text))

    def success(self, text):
        self.log.append(("success", text))

    def warning(self, text):
        self.log.append(("warning", text))

    def error(self, text):
        self.log.append(("error", text))

    def stop(self):
        self.log.append(("stop",))
        raise StopScript

    def button(self, label):
        self.log.append(("button", label))
        return self.button_value

    def chat_input(self, placeholder):
        self.log.append(("chat_input", placeholder))
        return self.chat_value

    def spinner(self, text):
        return self._ctx("spinner", text)

    def chat_message(self, role):
        return self._ctx("chat_message", role)

    def expander(self, label):
        return self._ctx("expander", label)

    @property
    def sidebar(self):
        return self._ctx("sidebar")

    def calls(self, kind):
        return [entry[1] for entry in self.log if entry[0] == kind]


@contextlib.contextmanager
def fake_streamlit_module(fake: FakeStreamlit):
    """Install `fake` as the "streamlit" module and restore only that entry afterwards.

    Other modules first imported during the run stay loaded, as in a real Streamlit server.
    (Restoring all of sys.modules would drop lazily imported chromadb modules, and the next
    run would open a second, separately cached Chroma backend on the same ./db.)
    """
    missing = object()
    previous = sys.modules.get("streamlit", missing)
    sys.modules["streamlit"] = fake
    try:
        yield
    finally:
        if previous is missing:
            del sys.modules["streamlit"]
        else:
            sys.modules["streamlit"] = previous


class OfflineTestCase(unittest.TestCase):
    """Runs each test in a fresh working directory with a Files/ folder and fake models."""

    with_pdfs = True

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._old_cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._old_cwd)
        clear_chroma_cache()
        self.addCleanup(clear_chroma_cache)
        self.files_dir = Path(self._tmp.name, "Files")
        self.files_dir.mkdir()
        if self.with_pdfs:
            write_sample_pdfs(self.files_dir)

        patcher = mock.patch.object(
            vector_store, "get_embedding_function", lambda: DeterministicFakeEmbedding(size=64)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.llm_log: list = []
        patcher = mock.patch.object(rag_engine, "ChatOllama", make_fake_chat_model(self.llm_log))
        patcher.start()
        self.addCleanup(patcher.stop)

        self.st = FakeStreamlit()

    def llm_calls(self):
        return [entry["call"] for entry in self.llm_log if "call" in entry]

    def build_index(self):
        with contextlib.redirect_stdout(None):
            return vector_store.create_or_update_vector_db()

    def run_app(self, button=False, chat=None):
        """Execute app.py once, like one Streamlit rerun, and return the recorded UI calls."""
        self.st.log = []
        self.st.button_value = button
        self.st.chat_value = chat
        with fake_streamlit_module(self.st), contextlib.redirect_stdout(None):
            try:
                runpy.run_path(str(REPO_ROOT / "app.py"), run_name="__main__")
            except StopScript:
                pass
        return self.st.log
