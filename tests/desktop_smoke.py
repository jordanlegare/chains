"""Exercise the desktop controller and Rust pipe with headless editor doubles."""
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import run
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desktop import ROOT, Scratchpad  # noqa: E402


class Controller(unittest.TestCase):
    def test_accept_and_feedback(self):
        with tempfile.TemporaryDirectory() as work:
            config = Path(work) / "words.yaml"
            config.write_text((ROOT / "words.yaml").read_text())
            (config.parent / "words.txt").write_text("hello hello help")
            run([ROOT / "target/release/industry", "words", "create", config], check=True)
            with patch("desktop.tk") as tk:
                pad = Scratchpad(Mock(), str(config))
                try:
                    pad.editor.get.return_value = "hell"
                    pad.learning.get.return_value = False
                    pad.refresh()
                    self.assertEqual(pad.last[1]["suggestions"][0], "hello")
                    pad.accept("hello")
                    pad.editor.delete.assert_called_with("insert - 4 chars", "insert")
                    pad.editor.insert.assert_called_with("insert", "hello ")
                    self.assertEqual(pad.last[1]["status"]["personal"], 0)
                    pad.learning.get.return_value = True
                    pad.accept("hello")
                    self.assertEqual(pad.last[1]["status"]["personal"], 1)
                    tk.Button.assert_called()
                finally:
                    pad.editor.get.return_value = ""
                    pad.close()


if __name__ == "__main__":
    unittest.main()
