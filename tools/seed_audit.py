"""Match declared seed ranges and archived paired rows for experiments 129 onward."""
import argparse
import ast
import csv
from dataclasses import dataclass

if __package__:
    from .catalog import ROOT, pages
    from .reproduce import recipe
else:
    from catalog import ROOT, pages
    from reproduce import recipe

REPORT = ROOT / 'docs' / 'seed_audit.md'


@dataclass(frozen=True)
class Entry:
    number: int
    script: str
    test: range
    calibration: dict
    paired: str | None
    count: int


def ranges(path):
    """Inspect literal declarations only. Imported earlier samples are not new draws."""
    result = {}
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        name = node.targets[0]
        if not isinstance(name, ast.Name) or name.id not in ('TEST', 'TRAIN', 'TUNE', 'REFERENCE'):
            continue
        call = node.value
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != 'range' or call.keywords or len(call.args) != 2
                or any(not isinstance(x, ast.Constant) or type(x.value) is not int for x in call.args)):
            raise ValueError(f'確認できない範囲　{path.name} {name.id}')
        interval = range(*(x.value for x in call.args))
        if name.id in result or not interval:
            raise ValueError(f'範囲が重複または空　{path.name} {name.id}')
        result[name.id] = interval
    return result


def check_ranges(entries):
    groups = [(interval.start, interval.stop, f'{e.number} {name}')
              for e in entries for name, interval in {'TEST': e.test, **e.calibration}.items()]
    groups.sort()
    for (_, stop, left), (start, _, right) in zip(groups, groups[1:]):
        if stop > start:
            raise ValueError(f'シード範囲の重複　{left} / {right}')


def check_pairs(paired, summary, test, *, selected=False, block=1):
    if len(test) % block:
        raise ValueError('最後のブロックが不足')
    expected = test[::block]
    with paired.open(newline='') as handle:
        reader = csv.reader(handle)
        if next(reader, [None])[0] != 'seed':
            raise ValueError(f'先頭列は seed　{paired.name}')
        seeds = [int(row[0]) for row in reader]
    if (not seeds or seeds != sorted(set(seeds)) or any(s not in expected for s in seeds)
            or (not selected and len(seeds) != len(expected))):
        raise ValueError(f'シードが重複、欠落、範囲外または順不同　{paired.name}')
    with summary.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'集計が空　{summary.name}')
    for row in rows:
        if 'seeds' in row and int(row['seeds']) != len(expected):
            raise ValueError(f'評価数が不一致　{summary.name}')
        field = ('common' if 'common' in row else 'common_seeds') if selected else 'seeds'
        if int(row[field]) != len(seeds):
            raise ValueError(f'組数が不一致　{summary.name}')
    return len(seeds)


def inspect(number):
    commands, outputs = recipe(number)
    script = commands[0].script
    declared = ranges(ROOT / script)
    test = declared.pop('TEST')
    if number < 161:
        return Entry(number, script, test, declared, None, 0)
    paired, = [f for f in outputs if f.endswith('_pairs.csv')]
    command, = [c for c in commands if paired in c.args]
    count = check_pairs(ROOT / paired, ROOT / command.target, test,
                        selected=number <= 196 or number in (208, 241),
                        block=32 if number == 219 else 1)
    return Entry(number, script, test, declared, paired, count)


def audit():
    entries = [inspect(int(p.stem)) for p in pages() if int(p.stem) >= 129]
    check_ranges(entries)
    return entries


def span(interval):
    return f'{interval.start}〜{interval.stop-1}'


def render(entries):
    n = sum(len(e.test) for e in entries)
    pairs = sum(e.count for e in entries)
    files = sum(e.paired is not None for e in entries)
    calibration = [(e.number, k, r) for e in entries for k, r in e.calibration.items()]
    total = sum(len(r) for _, _, r in calibration)
    lines = [
        '# 実験129以降の評価シードと比較対象',
        '',
        '[研究の概要](../README.md) ・ [実験一覧](experiments/README.md) ・ [再現手順](reproduce.md)',
        '',
        f'結果を収録した **{len(entries)}件の実験**で、新規評価用のシード計 **{n:,}個**に範囲の重複はありませんでした。',
        f'別に定義した調整・参照用の計{total:,}個も含めて照合しました。事前計画のみの実験は集計に含めていません。',
        '',
        '## 何を確認したか',
        '',
        '1. 各実験の最初の実行ファイルから、評価用の `TEST` と新たに定義した調整・参照用の範囲を読みました。表示は両端を含みます。',
        f'2. 実験161以降の比較表{files}個、合計{pairs:,}行について、先頭のシードが範囲内で重複せず、昇順で、行数が集計値と一致することを確認しました。',
        '3. 実験161〜196、208、241は比較条件を満たしたシードだけを載せるので、評価数と比較表の行数が異なります。選び方の妥当性はこの照合では判定しません。',
        '4. 全シードを使う比較表では欠落も検査しました。実験219は32系列を1ブロックとし、先頭シードが32ずつ進むことと全ブロックの個数を検査します。',
        '',
        'これはプログラムに明記した範囲と収録表の照合です。乱数列の統計的独立性を証明したり、検定の数や実験をまたいだ仮説の選び方を補正したりするものではありません。',
        '比較対象の絞り込みや以前の結果の利用は、各ページの条件と併せて確認してください。',
        '',
        '## 調整用の標本と以前の結果の利用',
        '',
        '|実験|用途|新しい範囲|個数|',
        '|---:|---|---:|---:|',
    ]
    roles = {'TRAIN': '学習', 'TUNE': '調整', 'REFERENCE': '参照'}
    for number, name, interval in calibration:
        lines.append(f'|[{number}](experiments/{number}.md)|{roles[name]}|{span(interval)}|{len(interval):,}|')
    lines.extend([
        '',
        '既存の標本を再利用した例もあります。以下は新規の評価数には足していません。',
        '',
        '- [129](experiments/129.md)は[128](experiments/128.md)の評価標本を学習に使いました。[133](experiments/133.md)は[132](experiments/132.md)の学習用範囲を引き継ぎました。',
        '- [202](experiments/202.md)は独立の評価に加え、[201](experiments/201.md)と202の両方で読み出し前のベクトルの長さを[事後点検](../trace_magnitudes.py)しています。',
        '- [216の計画](protocols/216.md)は[212](experiments/212.md)の参照標本と評価結果から長さに関する値を固定しています。[219の計画](protocols/219.md)も同じ参照表を使います。',
        '',
        '## 実験ごとの照合範囲',
        '',
        '実験番号から結果を、比較表の行数からその表を開けます。横線はシード別比較表の確認対象外を表します。',
        '',
        '|実験|評価用の範囲|評価数|比較表の行数|実行ファイル|',
        '|---:|---:|---:|---:|---|',
    ])
    for e in entries:
        link = f'[{e.count:,}](../{e.paired})' if e.paired else '—'
        lines.append(f'|[{e.number}](experiments/{e.number}.md)|{span(e.test)}|{len(e.test):,}|'
                     f'{link}|[{e.script}](../{e.script})|')
    lines.extend(['', '## 照合をやり直す', '',
                  'リポジトリ直下で `python tools/seed_audit.py` を実行すると、このページの内容も含めて照合できます。',
                  '数値の再シミュレーションには[再現手順](reproduce.md)を使ってください。'])
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='照合後に docs/seed_audit.md を更新')
    args = parser.parse_args()
    entries = audit()
    note = render(entries)
    if args.write:
        REPORT.write_text(note)
    elif not REPORT.is_file() or REPORT.read_text() != note:
        raise SystemExit('照合記録に差があります。確認後に --write で更新してください。')
    print(note.splitlines()[4])
    print(note.splitlines()[10])


if __name__ == '__main__':
    main()
