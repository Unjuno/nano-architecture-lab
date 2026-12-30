"""Build an offline, searchable view of published intervals from experiment 129 on."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

if __package__:
    from .catalog import ROOT, pages
    from .reproduce import recipe
    from .seed_audit import ranges
else:
    from catalog import ROOT, pages
    from reproduce import recipe
    from seed_audit import ranges


TEMPLATE = Path(__file__).with_suffix('.html')
RESULT = ROOT/'docs'/'results.html'
MARKER = '__PUBLISHED_INTERVALS__'


def topic(number):
    if number <= 196 or number in (208, 241):
        return '出力の混合と配分'
    if number in (238, 244, 249):
        return '16ビットでの保存'
    if number in (231, 232, 233, 234, 237, 242, 248, 250, 251, 252, 253, 254, 255, 256):
        return '指定キーを守る書き込み'
    return '指定した値の読み出し'


def entries(record, line):
    """Keep the original decimals. A row with both intervals has two entries."""
    if None in record or None in record.values():
        raise ValueError(f'CSV の列数が不正です。行 {line}')
    for prefix in ('joint_', ''):
        low, high = (record.get(prefix+side, '') for side in ('lower', 'upper'))
        if not low and not high:
            continue
        point, = [k for k in ('mean', 'mean_gap', 'gap') if record.get(k)]
        value = record[point]
        if (not low or not high or not all(math.isfinite(float(x)) for x in (value, low, high))
                or float(low) > float(high)):
            raise ValueError(f'数値または区間が不正です。行 {line}')
        context = [f'{k}={record[k]}' for k in ('pattern', 'lag', 'scope') if record.get(k)]
        key = record.get('metric') or record.get('term') or point
        # 208 and 241 store simultaneous secondary intervals in lower/upper.
        joint = bool(prefix) or bool(record.get('multiplier'))
        yield [line, ' '.join(context), key, value, low, high, int(joint)]


def study(page):
    n = int(page.stem)
    commands, outputs = recipe(n)
    tables = []
    for command in commands:
        if not command.target:
            continue
        with (ROOT/command.target).open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            if len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError(f'列名が重複しています。{command.target}')
            records = list(reader)
        rows = [entry for i, rec in enumerate(records, 2) for entry in entries(rec, i)]
        if rows:
            tables.append((command, rows, records[0]))
    if len(tables) != 1:
        raise ValueError(f'区間のある表を一つに特定できません。実験 {n}')
    command, intervals, first = tables[0]
    text = page.read_text(encoding='utf-8')
    title = text.splitlines()[0].split('　', 1)[1]
    pair = next((name for name in sorted(outputs) if name.endswith('_pairs.csv')), '')
    figure = re.search(r'!\[[^\]]*\]\(\.\./([a-z0-9_]+\.png)\)', text)
    image = figure[1] if figure else ''
    if image and not (ROOT/'docs'/image).is_file():
        raise ValueError(f'図が見つかりません。{image}')
    total = len(ranges(ROOT/commands[0].script)['TEST'])
    subset = next((int(first[k]) for k in ('used', 'common', 'common_seeds') if first.get(k)), 0)
    return dict(id=n, title=title, topic=topic(n), total=total, subset=subset,
                table=command.target, source=command.script, pair=pair, figure=image,
                plan=(ROOT/'docs'/'protocols'/page.name).is_file(), rows=intervals)


def studies():
    return [study(p) for p in reversed(pages()) if int(p.stem) >= 129]


def render(data):
    template = TEMPLATE.read_text(encoding='utf-8')
    if template.count(MARKER) != 1:
        raise ValueError('テンプレートの挿入位置が不正です')
    # One line per study keeps later additions separate in Git.
    blocks = [json.dumps(item, ensure_ascii=False, separators=(',', ':')) for item in data]
    encoded = '[\n'+',\n'.join(blocks)+'\n]'
    for char in ('<', '>', '&', '\u2028', '\u2029'):
        encoded = encoded.replace(char, f'\\u{ord(char):04x}')
    return template.replace(MARKER, encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='docs/results.html を再生成する')
    args = parser.parse_args()
    data = studies()
    content = render(data)
    if args.write:
        RESULT.write_text(content, encoding='utf-8')
    elif not RESULT.is_file() or RESULT.read_text(encoding='utf-8') != content:
        raise SystemExit('一覧を更新してください。python tools/result_browser.py --write')
    rows = [r for d in data for r in d['rows']]
    count = sum(r[-1] for r in rows)
    print(f'{len(data):,}件の実験、{len(rows):,}区間（同時 {count:,}、個別 {len(rows)-count:,}）')


if __name__ == '__main__':
    main()
