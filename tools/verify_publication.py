"""Trace studies 129–256 and their data to the published history of main."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import subprocess
from typing import NamedTuple

if __package__:
    from .reproduce import recipe
else:
    from reproduce import recipe


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT/'docs'/'publication.md'
URL = 'https://github.com/Unjuno/nano-architecture-lab'
NUMBERS = range(129, 257)


class Revision(NamedTuple):
    index: int
    commit: str
    blob: str


def git(*args, stdin=None):
    return subprocess.run(['git', *args], check=True, input=stdin, text=True, cwd=ROOT,
                          stdout=subprocess.PIPE).stdout


def history(log):
    """Collect versions along the first-parent chain, from oldest to newest."""
    changes = defaultdict(list)
    index = 0
    for line in log.splitlines():
        if line.startswith('@'):
            index += 1
            commit = line[1:]
            if not re.fullmatch('[0-9a-f]{40}', commit):
                raise ValueError('invalid commit')
        elif line:
            meta, path = line.split('\t', 1)
            if not index or not meta.startswith(':'):
                raise ValueError('invalid file history')
            blob, action = meta.split()[-2:]
            changes[path].append(Revision(index, commit, '' if action == 'D' else blob))
    return changes


def plan_path(number):
    if number == 198:
        return 'docs/experiments/197.md'
    return f'docs/protocols/{number}.md'


def record(number, changes, files):
    """Return the data and report revisions and distinct pre-result plan versions."""
    page = f'docs/experiments/{number}.md'
    commands, outputs = recipe(number)
    scripts = {c.script for c in commands}
    for name in [page, *outputs, *scripts]:
        if not changes.get(name) or not changes[name][0].blob:
            raise ValueError(f'{name} の初出が見つかりません')
    initial = {changes[name][0].commit for name in outputs}
    if len(initial) != 1:
        raise ValueError(f'実験{number}のCSVが同時に揃っていません')
    data = changes[min(outputs)][0]
    note = changes[page][0]
    if note.index < data.index or (number >= 196 and note.commit != data.commit):
        raise ValueError(f'実験{number}の本文とCSVの掲載順が不整合')
    if any(changes[name][-1].blob != changes[name][0].blob for name in outputs):
        raise ValueError(f'実験{number}に初出時と異なるCSVがあります')
    if any(changes[name][0].index > data.index for name in scripts):
        raise ValueError(f'実験{number}のCSVが実行ファイルより先に掲載されています')
    text = (ROOT/page).read_text()
    linked = set(re.findall(r'\]\(\.\./\.\./((?:tools/)?[a-z0-9_]+\.py)\)', text))
    figures = set(re.findall(r'!\[[^\n]*\]\(\.\./([a-z0-9_]+\.png)\)', text))
    files.update({page, *outputs, *scripts, *linked, *('docs/'+f for f in figures)})
    plans = []
    if number >= 196:
        path = plan_path(number)
        plans = [r for r in changes.get(path, []) if r.index < data.index and r.blob]
        if not plans:
            raise ValueError(f'実験{number}の結果より前の計画が見つかりません')
        if not any(p.startswith('tools/verify_') for p in linked):
            raise ValueError(f'実験{number}に検算へのリンクがありません')
        files.add(path)
    return data, note, plans, len(outputs)


def check_files(changes, files, hashes):
    for name, value in zip(sorted(files), hashes, strict=True):
        if not changes.get(name) or not changes[name][-1].blob or changes[name][-1].blob != value:
            raise ValueError(f'{name} が main の記録と一致しません')


def collect(changes, numbers=NUMBERS):
    files = set()
    records = {n: record(n, changes, files) for n in numbers}
    paths = ''.join(name+'\n' for name in sorted(files))
    hashes = git('hash-object', '--no-filters', '--stdin-paths', stdin=paths).splitlines()
    check_files(changes, files, hashes)
    return records, len(files)


def version(rev, path=None):
    target = 'blob/'+rev.commit+'/'+path if path else 'commit/'+rev.commit
    return f'[`{rev.commit[:7]}`]({URL}/{target})'


def render(records):
    recent = [n for n in sorted(records) if n >= 196]
    earlier = [n for n in sorted(records) if n < 196]
    count = sum(row[3] for row in records.values())
    lines = [
        '# 実験129〜256の結果が main に揃った履歴', '',
        '[研究の概要](../README.md) ・ [実験一覧](experiments/README.md) ・ [評価シード](seed_audit.md) ・ [再計算の照合記録](replication_audit.md)', '',
        f'**{len(records)}件の結果ページと出力CSV {count}個**を Git の履歴に照らして確認しました。',
        '実験名は現在の結果ページ、短い英数字はその時点の計画本文やコミットを開きます。',
        'CSV数には集計表のほか、実験ごとの比較表や推定係数などの出力を含みます。', '',
        '## 実験196〜256', '',
        f'{len(recent)}件とも結果ページと出力CSVが同じコミットで揃いました。計画は結果が出る前の初版を示します。',
        '矢印の右は初版の後に変更があった場合の、結果より前の最後の版です。実験198は実験197末尾の追試計画を参照します。',
        '確認できるのはコミットの順序です。計算の開始時刻や、計画変更の理由を Git の履歴だけから判断することはできません。', '',
        '|実験と現在の結果|計画の本文|結果とCSVの初出|CSV数|', '|---|---|---|---:|',
    ]
    for n in [*recent, *earlier]:
        if earlier and n == earlier[0]:
            lines.extend(['', '## 実験129〜195', '',
                          '先に収録されたCSVと、後に整理した個別の結果ページを分けて示します。', '',
                          '|実験と現在の結果|CSVの初出|個別ページの初出|CSV数|', '|---|---|---|---:|'])
        data, note, plans, size = records[n]
        if plans:
            links = [version(plans[0], plan_path(n))]
            if len(plans) > 1:
                links.append(version(plans[-1], plan_path(n)))
            left = ' → '.join(links)
        else:
            left = version(data)
        path = f'experiments/{n}.md'
        title = (ROOT/'docs'/path).read_text().splitlines()[0].removeprefix('# ')
        lines.append(f'|[{title}]({path})|{left}|{version(note)}|{size}|')
    lines.extend(['', '## 手元で確かめる', '',
                  '履歴を省略せずに取得したリポジトリで、対象ファイルが main と同じ状態のときに実行できます。', '',
                  '```sh', 'git fetch origin main', 'python tools/verify_publication.py --remote', '```', '',
                  '[照合プログラム](../tools/verify_publication.py)は main の第一親をたどり、各CSVの初出と現在のファイルが同じかを調べます。',
                  '実行コマンドのスクリプトがCSVの初出までにあること、現在の結果ページ、そこから参照する実装、テスト、検算、図、計画、CSVが手元と一致することも検査します。',
                  '`--remote` を省くと取得済みの origin/main を使います。数値を計算し直す場合は[再現手順](reproduce.md)を参照してください。', ''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='履歴表を再生成する')
    parser.add_argument('--remote', action='store_true', help='origin の main 先端と取得済みの版を照合する')
    args = parser.parse_args()
    if git('rev-parse', '--is-shallow-repository').strip() != 'false':
        parser.error('履歴を省略せずに取得したリポジトリが必要です')
    head = git('rev-parse', '--verify', 'refs/remotes/origin/main').strip()
    if args.remote and git('ls-remote', '--exit-code', 'origin', 'refs/heads/main').split()[0] != head:
        parser.error('最新の main を取得してください')
    changes = history(git('log', '--first-parent', '--diff-merges=first-parent', '--reverse',
                          '--raw', '--no-abbrev', '--format=@%H', '--no-renames', head))
    records, nfiles = collect(changes)
    table = render(records)
    if args.write:
        PAGE.write_text(table)
    elif PAGE.read_text() != table:
        parser.error('履歴表と main の記録が違います')
    else:
        check_files(changes, {'docs/publication.md'}, [git(
            'hash-object', '--no-filters', 'docs/publication.md').strip()])
    print(f'main {head[:12]}　{len(records)}件の履歴と{nfiles}ファイルが一致しました。')


if __name__ == '__main__':
    main()
