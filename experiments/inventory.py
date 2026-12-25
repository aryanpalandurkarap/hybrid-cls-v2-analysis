"""Index tracked files and Python symbols without importing upstream code."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / 'hybrid-cls-v2-upstream'
COMMIT = subprocess.check_output(['git', '-C', str(UP), 'rev-parse', 'HEAD'], text=True).strip()
OUT = ROOT / 'sources'
OUT.mkdir(exist_ok=True)
files = subprocess.check_output(['git', '-C', str(UP), 'ls-files'], text=True).splitlines()
records = []
symbols = []
for name in files:
    p = UP / name
    raw = p.read_bytes()
    rec = {'path': name, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    try:
        s = raw.decode('utf-8-sig')
        rec['lines'] = len(s.splitlines())
    except UnicodeDecodeError:
        s = None
    if name.endswith('.py') and s is not None:
        tree = ast.parse(s)
        def visit(nodes, prefix=''):
            for n in nodes:
                if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    label = prefix + n.name
                    calls = sorted({ast.unparse(x.func) for x in ast.walk(n) if isinstance(x, ast.Call)})
                    symbols.append({'file': name, 'name': label, 'kind': type(n).__name__,
                                    'start': n.lineno, 'end': n.end_lineno,
                                    'doc': ast.get_docstring(n), 'calls': calls})
                    visit(n.body, label + '.')
        visit(tree.body)
    records.append(rec)
(OUT / 'upstream-inventory.json').write_text(json.dumps({'commit': COMMIT, 'files': records}, indent=2), encoding='utf-8')
(OUT / 'symbol-index.json').write_text(json.dumps(symbols, indent=2), encoding='utf-8')
(OUT / 'upstream-commit.txt').write_text(COMMIT + '\n', encoding='utf-8')
for name in files:
    if name.endswith('.py'):
        print(name)
        for x in symbols:
            if x['file'] == name and x['name'].count('.') <= 1:
                print(f"  {x['start']}-{x['end']} {x['name']}")
print(f'{len(records)} tracked files; {len(symbols)} Python symbols')
