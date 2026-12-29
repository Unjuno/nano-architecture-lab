"""Check the offline index against published data and exercise its actual JS."""
import csv
import io
import json
import re
import shutil
import subprocess
import unittest

from tools import catalog
from tools import result_browser as browser


class ResultBrowserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = browser.studies()
        cls.by_id = {item['id']: item for item in cls.data}
        cls.page = browser.RESULT.read_text(encoding='utf-8')

    def test_published_page_is_current_and_offline(self):
        self.assertEqual(browser.render(self.data), self.page)
        self.assertNotIn(' src=', self.page)
        self.assertNotIn('fetch(', self.page)
        self.assertNotIn(browser.MARKER, self.page)
        records = self.page.split('<script id="records" type="application/json">')[1].split('</script>')[0]
        self.assertEqual(json.loads(records), self.data)
        for path in re.findall(r'href="https://github.com/Unjuno/nano-architecture-lab/blob/main/([^"]+)"', self.page):
            self.assertTrue((catalog.ROOT/path).is_file(), path)
        expected = [int(p.stem) for p in catalog.pages() if int(p.stem) >= 129]
        self.assertEqual([d['id'] for d in self.data], expected[::-1])

    def test_every_interval_and_source(self):
        for item in self.data:
            n = item['id']
            with self.subTest(study=n):
                for key in ('source', 'table', 'pair'):
                    if item[key]:
                        self.assertTrue((catalog.ROOT/item[key]).is_file())
                if item['figure']:
                    self.assertTrue((catalog.ROOT/'docs'/item['figure']).is_file())
                if item['plan']:
                    self.assertTrue((catalog.ROOT/'docs'/'protocols'/f'{n}.md').is_file())
                self.assertTrue(0 <= item['subset'] <= item['total'])
                with (catalog.ROOT/item['table']).open(encoding='utf-8', newline='') as f:
                    records = list(csv.DictReader(f))
                found = {(r[0], r[-1]): r for r in item['rows']}
                self.assertEqual(len(found), len(item['rows']))
                for line, record in enumerate(records, 2):
                    for prefix in ('joint_', ''):
                        if not record.get(prefix+'lower'):
                            continue
                        joint = int(bool(prefix) or (n in (208, 241) and record['scope'] == 'secondary'))
                        row = found.pop((line, joint))
                        point = record.get('mean') or record.get('mean_gap') or record['gap']
                        self.assertEqual(row[3:6], [point, record[prefix+'lower'], record[prefix+'upper']])
                        if record.get('metric') or record.get('term'):
                            self.assertEqual(row[2], record.get('metric') or record['term'])
                self.assertFalse(found)
        self.assertEqual((self.by_id[219]['total'], self.by_id[208]['subset']), (32768, 1571))
        self.assertEqual([r[-1] for r in self.by_id[208]['rows']], [0, 1, 1, 1, 1])

    def test_safety_and_invalid_rows(self):
        item = {'title': '"</script><b>&\u2028\u2029'}
        source = browser.render([item]).split('id="records" type="application/json">')[1].split('</script>')[0]
        self.assertNotIn('<', source)
        self.assertEqual(json.loads(source), [item])
        row = dict(metric='gap', mean='-1.0', lower='-2', upper='0')
        for fields in ({'upper': ''}, {'lower': '5'}, {'mean': 'NaN'}, {'upper': 'inf'},
                       {'mean': None}, {None: ['extra']}, {'gap': '1'}):
            with self.assertRaises(ValueError):
                list(browser.entries(row | fields, 9))
        self.assertEqual(list(browser.entries(dict(metric='only', mean='1'), 9)), [])

    @unittest.skipUnless(shutil.which('node'), 'Node.js runs the browser search code')
    def test_search_and_export(self):
        source = self.page.split('<script id="search-model">')[1].split('</script>')[0]
        code = source + """
const data = JSON.parse(require('fs').readFileSync(0, 'utf8')).map(indexStudy);
const check = require('assert').strict;
const query = opt => filterStudies(data, opt);
const [found] = query({term:"実験２５０ σ=1.00 C−J"});
check.equal(found.rows.length, 24);
const [negative] = query({term:"#250  sigma=1.00  C_minus_J",sign:"below"});
check.equal(negative.rows.length, 8);
check.equal(query({term:"250",kind:"0"}).length, 0);
check.equal(query({term:"250",topic:"出力の混合と配分"}).length, 0);
check.equal(query({term:"129",kind:"1"})[0].rows.length, 10);
check.equal(query({term:"208",sign:"zero"})[0].rows.length, 2);
check.equal(query({term:"219 β=0.5"}).length, 1);
check.equal(query({term:"219 208"}).length, 0);
check.equal(positionOf([0, "", "", "0", "0", "1"]), "zero");
check.equal(positionOf([0, "", "", "0", "-1", "0"]), "zero");
check.equal(number("-0.000000123456789"), "−1.23457e−7");
const test = {...negative.item, title:'comma, "test"'};
process.stdout.write(csvText(test, negative.rows));
"""
        result = subprocess.check_output(['node', '-e', code], text=True, timeout=60,
                                         input=json.dumps([self.by_id[n] for n in (129, 208, 219, 250)]))
        export = list(csv.DictReader(io.StringIO(result)))
        self.assertEqual(len(export), 8)
        for row in export:
            self.assertEqual(row['title'], 'comma, "test"')
            self.assertEqual(row['experiment'], '250')
            self.assertEqual(row['interval'], 'joint')
            source, = [r for r in self.by_id[250]['rows'] if r[0] == int(row['record'])]
            self.assertEqual([row[k] for k in ('context', 'metric', 'estimate', 'lower', 'upper')], source[1:6])
            self.assertLess(float(row['upper']), 0)
