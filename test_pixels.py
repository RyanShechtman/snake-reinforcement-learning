"""No network access or Chrome needed. Install the pinned npm packages first."""
import json
import subprocess
import unittest

from snake_player import ROOT, SnakePolicy, model, parse


class PixelTests(unittest.TestCase):
    def test_visual_transfer(self):
        result = subprocess.run(["node", "transfer/test_pixels.cjs"], cwd=ROOT, text=True,
                                input=json.dumps(model()), capture_output=False,
                                stdout=subprocess.PIPE, check=True)
        print(result.stdout.strip())
        self.assertEqual(json.loads(result.stdout),
                         dict(trials=96, invalid=15, targets=81, stalls=0, collisions=0, moves=6288))

    def test_nonbrowser_policy(self):
        with SnakePolicy(12, 9, wrap=True) as player:
            self.assertEqual(player.act([(0, 4), (0, 5)], (11, 4), "up"), "left")
            self.assertEqual(player.act([(0, 4), (11, 4)], (1, 4), "right"), "right")
            self.assertEqual(player.act([(2, 4)], (2, 3), "right"), "up")
            with self.assertRaisesRegex(ValueError, "outside"):
                player.act([(12, 0)], (0, 1), "down")
            with self.assertRaisesRegex(ValueError, "heading"):
                player.act([(0, 4), (11, 4)], (1, 4), "down")
            with self.assertRaisesRegex(ValueError, "occupied"):
                player.act([(0, 4)], (0, 4), "right")
            self.assertEqual(player.act([(0, 4)], (1, 4), "up"), "right")

    def test_configuration(self):
        opts = parse(["--demo", "wasm", "--target", "5"])
        self.assertTrue(opts.screen and opts.delay)
        self.assertEqual(opts.grid, [32, 16])
        opts = parse(["--url", "https://example.org/", "--grid", "14x12",
                      "--heading", "left", "--wrap", "--food", "ff00aC"])
        self.assertEqual((opts.heading, opts.food), (3, [255, 0, 172]))
        self.assertIsNone(opts.click)
        self.assertFalse(opts.delay)


if __name__ == "__main__":
    unittest.main()
