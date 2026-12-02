"""Run the relocated VLM dashboard against the existing synthetic fixture."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from vlm.make_synthetic_data import make


class FrontendTests(unittest.TestCase):
    def test_reads_synthetic_scenes(self):
        frontend = Path(__file__).resolve().parents[1] / 'vlm' / 'frontend.py'
        with TemporaryDirectory() as temporary:
            make(Path(temporary))
            with patch.dict(os.environ, {'RS_DATA_DIR': temporary}):
                app = AppTest.from_file(str(frontend), default_timeout=60).run()
        self.assertFalse(app.exception, [exc.message for exc in app.exception])
        self.assertIn('Regions', [element.label for element in app.metric])
