"""Check the offline graph against the general joint optimizer and curvature formula."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np

from examples.crossed_two_point import control, direct, local_threshold, root_bounds
from loss_curvature import curvature, prediction


PAGE = Path(__file__).resolve().parent/'docs'/'crossover.html'


class CrossoverTests(unittest.TestCase):
    def test_offline_sources(self):
        text = PAGE.read_text(encoding='utf-8')
        links = re.findall(r'href="https://github.com/Unjuno/nano-architecture-lab/blob/main/([^"]+)"', text)
        self.assertEqual(len(links), 3)
        for path in links:
            self.assertTrue((PAGE.parents[1]/path).is_file())
        self.assertNotIn(' src=', text)
        self.assertNotIn('fetch(', text)
        self.assertIn('0.292956', text)
        self.assertIn('0.293151', text)

    @unittest.skipUnless(shutil.which('node'), 'Node.js needed to run the offline example')
    def test_graph_on_both_sides_of_the_crossings(self):
        code = PAGE.read_text(encoding='utf-8').split('<script id="model">')[1].split('</script>')[0]
        weights = sorted({round(v, 6) for v in np.linspace(.001, .999, 23)} |
                         {.0625, .25, .292955, .292956, .293, .293151, .293152})
        program = code+"""
const weights = JSON.parse(require('fs').readFileSync(0,'utf8'));
for (const x of [0,-1,1,NaN,Infinity]) require('assert').throws(()=>evaluate(x),RangeError);
console.log(JSON.stringify([exactRoot,localRoot,weights.map(evaluate)]));
"""
        exact, approx, data = json.loads(subprocess.check_output(
            ['node', '-e', program], input=json.dumps(weights), text=True, timeout=60))
        self.assertAlmostEqual(exact, float(root_bounds('C')[0]), places=11)
        self.assertAlmostEqual(approx, float(local_threshold()), places=13)
        for weight, got in zip(weights, data, strict=True):
            model = control(weight)
            g = curvature(model, .45, model.optima(.45))
            predicted = prediction(g, .45, .1, 8, 16)[0]
            expected = [direct(weight, 'C'), direct(weight, 'X'), predicted]
            observed = [got[name]/1.e6 for name in 'cxq']
            np.testing.assert_allclose(observed, expected, atol=1.e-13, rtol=0.)
            np.testing.assert_array_equal(np.sign(observed), np.sign(expected))


if __name__ == '__main__':
    unittest.main()
