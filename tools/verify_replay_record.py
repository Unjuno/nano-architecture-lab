"""Check the links, counts and optional Git snapshot identities of the replay log."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

if __package__:
    from .reproduce import recipe
else:
    from reproduce import recipe


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / 'docs' / 'replication_audit.md'
HEADER = re.compile(r'## \[`([0-9a-f]{7})`\]\(https://github\.com/Unjuno/nano-architecture-lab/tree/([0-9a-f]{40})\) での照合')
ROW = re.compile(r'\|\[(\d+)　(.+)\]\(experiments/(\d{3})\.md\)\|(\d+)\|([0-9,]+)\|([0-9,]+)\|')


def entries(text):
    reference = None
    result = {}
    for line in text.splitlines():
        if line.startswith('## '):
            reference = None
        if line.startswith('## ['):
            parsed = HEADER.fullmatch(line)
            if parsed is None or parsed[1] != parsed[2][:7]:
                raise ValueError('照合元のコミットが不正')
            reference = parsed[2]
        if line.startswith('|['):
            fields = ROW.fullmatch(line)
            if fields is None or reference is None:
                raise ValueError('照合表の形式が不正')
            number = int(fields[1])
            if number in result or int(fields[3]) != number:
                raise ValueError('実験番号が重複するかリンク先が不一致')
            counts = tuple(int(x.replace(',', '')) for x in fields.groups()[3:])
            result[number] = reference, fields[2], counts
    if not result:
        raise ValueError('照合した実験の記録がない')
    return result


def check_commit(reference, name):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()

    if git('rev-parse', f'{reference}:{name}') != git('hash-object', name):
        raise ValueError(f'{name} が {reference[:7]} の収録ファイルと異なる')


def coverage(listed):
    """Report the fixed publication range separately from earlier replays."""
    counts = [values for n, (_, _, values) in listed.items() if 129 <= n <= 256]
    files = sum(v[0] for v in counts)
    cells = sum(v[2] for v in counts)
    return (f'このうち[実験129〜256](publication.md)は128件中 **{len(counts)}件**、'
            f'CSV {files:,}個、{cells:,}セルです。')


def verify(text, *, commits=False):
    listed = entries(text)
    files = cells = 0
    for n, (reference, title, expected) in listed.items():
        note = ROOT / 'docs' / 'experiments' / f'{n:03}.md'
        if note.read_text().splitlines()[0] != f'# {n:02}　{title}':
            raise ValueError(f'実験{n}の見出しが不一致')
        _, outputs = recipe(n)
        count = total = 0
        for name in sorted(outputs):
            if commits:
                check_commit(reference, name)
            with (ROOT/name).open(newline='') as handle:
                for row in csv.reader(handle):
                    count += 1
                    total += len(row)
        if expected != (len(outputs), count, total):
            raise ValueError(f'実験{n}のファイル数、行数またはセル数が不一致')
        files += len(outputs)
        cells += total
    summary = f'**{len(listed)}件の実験を再実行し、{files:,}個のCSV、{cells:,}セルの一致を確認しました。**'
    if text.splitlines().count(summary) != 1:
        raise ValueError('照合範囲の集計が不一致')
    if text.splitlines().count(coverage(listed)) != 1:
        raise ValueError('実験129〜256の照合範囲が不一致')
    return len(listed), files, cells


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='再計算の照合記録と収録表の整合性を確認します。')
    parser.add_argument('--commits', action='store_true', help='各記録のコミットと収録表を Git で照合します。')
    args = parser.parse_args()
    studies, outputs, total = verify(RECORD.read_text(), commits=args.commits)
    print(f'記録と収録表が一致　{studies}実験、{outputs}個のCSV、{total:,}セル')
    if args.commits:
        print('収録表を実行時のコミットとも照合しました。')
