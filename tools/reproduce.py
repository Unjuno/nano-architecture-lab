"""Run one numbered experiment in a clean directory and compare its archived CSVs."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from itertools import zip_longest
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .catalog import NOTES, ROOT
else:
    from catalog import NOTES, ROOT


@dataclass(frozen=True)
class Command:
    script: str
    args: tuple
    source: str | None
    target: str | None
    single_thread: bool


def parse(line):
    """Translate the small command format used by the notes without invoking a shell."""
    tokens = shlex.split(line)
    single = tokens[:1] == ['OPENBLAS_NUM_THREADS=1']
    if single:
        tokens.pop(0)
    if (len(tokens) < 2 or tokens[0] != 'python'
            or not re.fullmatch(r'[a-z0-9_]+\.py', tokens[1])):
        raise ValueError(f'未対応のコマンド　{line}')
    args, files = [], {}
    rest = iter(tokens[2:])
    for token in rest:
        if token in ('<', '>'):
            name = next(rest, '')
            if token in files or not re.fullmatch(r'[a-z0-9_]+\.csv', name):
                raise ValueError(f'入出力の指定を確認してください　{line}')
            files[token] = name
        elif re.fullmatch(r'--[a-z-]+|[a-z0-9_]+\.csv', token):
            args.append(token)
        else:
            raise ValueError(f'未対応の引数　{token}')
    return Command(tokens[1], tuple(args), files.get('<'), files.get('>'), single)


def recipe(number):
    page = NOTES / f'{number:03}.md'
    if not page.is_file():
        raise ValueError(f'実験{number}の記録が見つかりません')
    section = page.read_text().split('\n## 再現\n')[1]
    commands = [parse(line) for line in section.split('```sh\n')[1].split('\n```')[0].splitlines()]
    outputs = set(re.findall(r'\]\(\.\./\.\./([a-z0-9_]+\.csv)\)', section))
    scripts = set(re.findall(r'\]\(\.\./\.\./([a-z0-9_]+\.py)\)', section))
    if not outputs:
        raise ValueError(f'実験{number}の出力ファイルが未登録です')
    for cmd in commands:
        if cmd.script not in scripts or not (ROOT / cmd.script).is_file():
            raise ValueError(f'実装が未登録です　{cmd.script}')
        if cmd.target and cmd.target not in outputs:
            raise ValueError(f'出力が未登録です　{cmd.target}')
    return commands, outputs


def execute(cmd, work):
    environment = dict(os.environ, MPLBACKEND='Agg')
    if cmd.single_thread:
        environment['OPENBLAS_NUM_THREADS'] = '1'
    with ExitStack() as stack:
        source = stack.enter_context((work / cmd.source).open('rb')) if cmd.source else None
        target = stack.enter_context((work / cmd.target).open('wb')) if cmd.target else None
        subprocess.run([sys.executable, '-B', str(ROOT / cmd.script), *cmd.args],
                       cwd=work, stdin=source, stdout=target, env=environment, check=True)


def first_difference(reference, result):
    """Report the first differing CSV cell, allowing platform-specific line endings."""
    if not result.is_file():
        return '出力なし'
    with reference.open(newline='') as a, result.open(newline='') as b:
        for i, (left, right) in enumerate(zip_longest(csv.reader(a), csv.reader(b)), 1):
            if left is None or right is None:
                return f'{i}行目で行数が異なります'
            for j, (x, y) in enumerate(zip_longest(left, right), 1):
                if x != y:
                    return f'{i}行{j}列　収録値 {x!r}　再計算値 {y!r}'
    return None


def reproduce(number, keep=None, figures=False):
    commands, outputs = recipe(number)
    if keep is not None and keep.exists():
        raise FileExistsError(f'保存先が既にあります　{keep}')
    with TemporaryDirectory(prefix=f'nano-{number:03}-') as temp:
        work = Path(temp)
        # Some early scripts read precomputed weights by name, without an argument.
        # Never seed the working directory with any of the outputs being checked.
        for source in ROOT.glob('*.csv'):
            if source.name not in outputs:
                shutil.copyfile(source, work / source.name)
        for cmd in commands:
            if cmd.script.startswith('plot_') and not figures:
                continue
            print(f'実行　{cmd.script}', flush=True)
            execute(cmd, work)
        ok = True
        if keep is not None:
            keep.mkdir()
        for name in sorted(outputs):
            path = work / name
            difference = first_difference(ROOT / name, path)
            print(f'{name}　{difference or "一致"}')
            ok &= difference is None
            if keep is not None and path.is_file():
                shutil.copyfile(path, keep / name)
        if keep is not None and figures:
            for path in work.glob('*.png'):
                shutil.copyfile(path, keep / path.name)
        return ok


def main():
    parser = argparse.ArgumentParser(description='1件の実験を一時ディレクトリで実行し、収録CSVと比較します。')
    parser.add_argument('number', type=int, help='実験番号')
    parser.add_argument('--keep', type=Path, help='出力の保存先となる新規ディレクトリ')
    parser.add_argument('--figures', action='store_true', help='付属の図も生成します（要 Matplotlib）')
    args = parser.parse_args()
    try:
        return 0 if reproduce(args.number, args.keep, args.figures) else 1
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.exit(main())
