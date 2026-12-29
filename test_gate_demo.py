"""Check the interactive model against the state update and geometric solution."""
import itertools
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np

import guarded_write
import lab


PAGE = Path(__file__).parent / 'docs' / 'gate_demo.html'


class GateDemoTests(unittest.TestCase):
    def test_links_and_offline_code(self):
        page = PAGE.read_text(encoding='utf-8')
        targets = re.findall(r'href="https://github.com/Unjuno/nano-architecture-lab/blob/main/([^"]+)"', page)
        self.assertGreaterEqual(len(targets), 3)
        for target in targets:
            self.assertTrue((PAGE.parents[1] / target).is_file(), target)
        self.assertNotIn(' src=', page)
        self.assertNotIn('fetch(', page)

    @unittest.skipUnless(shutil.which('node'), 'Node.js needed to run the offline example')
    def test_displayed_model(self):
        source = PAGE.read_text(encoding='utf-8').split('<script id="model">')[1].split('</script>')[0]
        grid = itertools.product([0, .7, 1], [0, .5, 1], [0, .25, 1], [0, .1, .8, .999], [False, True])
        settings = [dict(zip(('alpha', 'beta', 'gate', 'rho', 'guard'), row)) for row in grid]
        program = source + """
const grid = JSON.parse(require('fs').readFileSync(0, 'utf8'));
require('assert').throws(() => calculate({...grid[0], rho:1}), RangeError);
console.log(JSON.stringify(grid.map(calculate)));
"""
        actual = json.loads(subprocess.check_output(
            ['node', '-e', program], input=json.dumps(settings), text=True, timeout=60))
        self.assertEqual(len(settings), len(actual))
        anchor, value = np.eye(2)[:, None, :]
        state = anchor[:, :, None] * anchor[:, None, :]
        for case, response in zip(settings, actual):
            a, b, g, r, guard = case.values()
            k = np.array([[r, np.sqrt(1-r*r)]])
            if guard:
                direction = b * guarded_write.capped(k, anchor, None)
                residual = value - (k[:, None] @ (a * state))[:, 0]
                updated = a * state + direction[:, :, None] * residual[:, None]
                _, visible = lab.step(updated, k, value, anchor, beta=0., gate=g)
            else:
                updated, visible = lab.step(state, k, value, anchor, alpha=a, beta=b, gate=g)
            _, stored = lab.step(updated, k, value, anchor, beta=0.)
            _, recent = lab.step(updated, k, value, k, beta=0.)
            expected = dict(visible=visible[0], stored=stored[0], recent=recent[0],
                            power=(visible**2).sum(), error=((stored-anchor)**2).sum(),
                            newError=((recent-value)**2).sum(), energy=((updated-a*state)**2).sum())
            self.assertEqual(expected.keys(), response.keys())
            for key, target in expected.items():
                np.testing.assert_allclose(response[key], target, rtol=1.e-12, atol=1.e-14,
                                           err_msg=f'{case} {key}')


if __name__ == '__main__':
    unittest.main()
