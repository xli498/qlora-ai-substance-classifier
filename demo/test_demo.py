"""Run with python demo/test_demo.py. No model, network or Gradio required."""
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import explore


class DemoTests(unittest.TestCase):
    def test_published_error_files(self):
        records = explore.collect(Path(__file__).resolve().parents[1] / "results")
        self.assertEqual(len(records), 143)
        self.assertEqual(sum(len(r["runs"]) == 3 for r in records), 39)
        self.assertEqual([sum(key in r["runs"] for r in records) for key in explore.RUNS], [103, 89, 74])
        self.assertNotIn("</script><img", explore.render([{"text": "</script><img"}]))

    @patch("app.jev_score_1to5")
    def test_local(self, score):
        text = "<b>人工智能</b>" + "年报。" * 1000 + "专属关键词智能制造"
        result, evidence, marked, note = app.predict(text, False)
        score.assert_not_called()
        self.assertEqual(marked.count("<mark>"), 1)
        self.assertNotIn("专属", evidence + marked)
        self.assertNotIn("<b>", evidence + marked)
        self.assertIn("3000", note)

    @patch("app.JEV", __file__)
    @patch("app.jev_score_1to5")
    def test_scoring_and_failure(self, score):
        score.return_value = (4, {4: 1.0})
        self.assertIn("4.00", app.predict(app.EXAMPLE_SUBSTANTIAL)[0])
        score.side_effect = RuntimeError("PRIVATE DATA")
        failed = app.predict(app.EXAMPLE_SUBSTANTIAL)
        self.assertNotIn("PRIVATE DATA", str(failed))
        self.assertIn("人工智能", failed[1])


if __name__ == "__main__":
    unittest.main()
