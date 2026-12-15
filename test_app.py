"""Run from the project root with python -m unittest test_app."""
import unittest
from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

from difficulty import text_fields, transform


class PredictionTest(unittest.TestCase):
    def test_form_displays_raw_regression(self):
        root = Path(__file__).resolve().parent
        app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()

        def click(name):
            next(b for b in app.button if b.label == name).click().run()
            self.assertFalse(app.exception or app.error)

        click("Predict difficulty")
        self.assertTrue(app.warning)
        click("Try example")
        statement, inputs, outputs = [field.value for field in app.text_area]
        self.assertIn("1 <= target <= 40", statement)
        self.assertNotIn("Input:", statement)
        for n in range(1, 4):
            self.assertIn(f"Example {n}: Input:", inputs)
            self.assertIn(f"Example {n}: Output:", outputs)
        self.assertIn("Explanation:", outputs)
        model = joblib.load(root / "models" / "difficulty.joblib")
        for statement_only in (False, True):
            if statement_only:
                click("Clear")
                self.assertFalse(any(field.value for field in app.text_area))
                app.text_area[0].set_value("Find the sum of two integers.").run()
            row = text_fields(*(field.value for field in app.text_area))
            features, _ = transform(model, [row])
            raw = model["score"].predict(features)[0]
            click("Predict difficulty")
            self.assertTrue(app.markdown[-1].value.endswith(f"{raw:.1f}/10"))
