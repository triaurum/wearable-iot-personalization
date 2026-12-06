"""Fresh numerical results remain visible while published plot limits stay fixed."""
from pathlib import Path
import importlib.util
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class PlotRanges(unittest.TestCase):
    def render(self, source):
        # Loading and rendering stay in a temporary output tree.
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            (stage / "scripts").mkdir()
            shutil.copyfile(ROOT / "scripts/plot_figures.py", stage / "scripts/plot_figures.py")
            shutil.copytree(ROOT / "assets/published", stage / "assets/published")
            with patch.dict(os.environ, {"IOTJ_FIGURE_SOURCE": source,
                                         "IOTJ_FIGURE_DATA": str(stage / "assets/published")}):
                spec = importlib.util.spec_from_file_location("range_plot", stage / "scripts/plot_figures.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

            def stat(value):
                return dict(v=value, ci=[value - 5, value + 5])

            for row in module.DATA["benefit"]:
                row.update(before=stat(40), after=stat(-35), drop=stat(-25))
            for row in module.DATA["shares"]:
                row.update(habit=stat(60), appearance=stat(-45))
            module.PATHS[0].update(total=40, habit=60, appearance=-20,
                                   signal_candidate=-45, final_candidate=85)
            for row in module.DATA["standardization"]:
                row.update(observed=-80, seen=0, standardized=90)
            for row in module.SEL["orientation"]:
                row["difference"] = stat(40 if row["dataset"] == "C24" else -60)
            for index, row in enumerate(module.SEL["candidate_choices"]):
                row["difference"] = stat(55 if index else -45)

            plots = {}

            def capture(fig, name):
                plots[name] = [(ax.get_xlim(), ax.get_ylim(), ax.get_xticks().tolist(),
                                ax.get_yticks().tolist()) for ax in fig.axes]
                module.plt.close(fig)

            module.save = capture
            for function in (module.benefit, module.shares, module.standardization, module.selection):
                function()
            return plots

    def assert_visible(self, limits, low, high):
        self.assertLess(limits[0], low)
        self.assertGreater(limits[1], high)

    def test_computed_intervals_seed_points_and_stack_endpoints_fit(self):
        plots = self.render("computed")
        benefit = plots["figure3-benefit"]
        self.assert_visible(benefit[0][1], -40, 45)
        self.assert_visible(benefit[1][1], -30, -20)
        # The categorical horizontal axis remains unchanged.
        self.assertEqual(benefit[0][0], (-0.6, 3.6))
        shares = plots["figure4-shares"]
        self.assert_visible(shares[0][1], -50, 65)
        # Mixed-sign stacks can extend beyond the total at either end.
        self.assert_visible(shares[1][0], -45, 60)
        self.assertEqual(shares[1][1], (-0.72, 1.78))
        self.assert_visible(plots["figure5-standardization"][0][1], -80, 90)
        selection = plots["figure6-selection"]
        self.assert_visible(selection[0][1], 35, 45)
        self.assert_visible(selection[1][1], -65, -55)
        self.assert_visible(selection[2][1], -50, 60)
        self.assertEqual(selection[0][0], (7, 98))

    def test_published_limits_and_ticks_are_preserved(self):
        plots = self.render("published")
        expected = {
            "figure3-benefit": [(-8, 21), (0, 15)],
            "figure4-shares": [(-11.5, 7.4), (-0.72, 1.78)],
            "figure5-standardization": [(-4.6, 7.2)],
            "figure6-selection": [(-5.6, 10.6), (-5.6, 10.6), (-2.4, 7.8)],
        }
        for name, limits in expected.items():
            self.assertEqual([axis[1] for axis in plots[name]], limits)
        self.assertEqual(plots["figure3-benefit"][0][3], [-5, 0, 5, 10, 15, 20])
        self.assertEqual(plots["figure4-shares"][1][0], (-10.6, 0))
        self.assertEqual(plots["figure4-shares"][1][2], [-10, -8, -6, -4, -2, 0])
        self.assertEqual(plots["figure6-selection"][0][3], [-5, 0, 5, 10])


if __name__ == "__main__":
    unittest.main()
