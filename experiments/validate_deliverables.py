"""Check local links, pinned source ranges, provenance and expected output evidence."""
import ast
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[1]
UP=ROOT.parent/'hybrid-cls-v2-upstream'
required=['fundamentals','repository-breakdown','architecture','source-code-analysis','mathematical-analysis',
          'experiments','benchmark-results','competitor-analysis','limitations','business-use-cases','diagrams',
          'interactive-demo','sources']
errors=[]
for d in required:
    if not (ROOT/d).is_dir():errors.append(f'Missing directory {d}')
assert (ROOT/'README.md').is_file()
inventory=json.loads((ROOT/'sources/upstream-inventory.json').read_text())
actual_commit=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()
if actual_commit!=inventory['commit']:errors.append('Upstream commit changed')
for record in inventory['files']:
    p=UP/record['path']
    if hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:errors.append('Changed upstream '+record['path'])
files=[]
for p in ROOT.rglob('*'):
    rel=p.relative_to(ROOT)
    if p.is_file() and not any(part in ['.venv','.git','__pycache__','.cache'] for part in rel.parts):files.append(p)
link_count=0
source_count=0
for p in files:
    if p.suffix=='.py':
        try:ast.parse(p.read_text(encoding='utf-8'))
        except SyntaxError as e:errors.append(f'Python syntax {p}: {e}')
    if p.suffix=='.json':
        try:json.loads(p.read_text(encoding='utf-8'))
        except Exception as e:errors.append(f'JSON {p}: {e}')
    if p.suffix=='.md':
        text=p.read_text(encoding='utf-8')
        for raw in re.findall(r'\[[^\]\n]*\]\(([^)\n]+)\)',text):
            url=raw.strip('<>')
            if url.startswith(('https://','http://')):
                match=re.search(r'/blob/([a-f0-9]{40})/([^#]+)(?:#L(\d+))?',url)
                if match and 'Symbolia-Assurance/hybrid-cls-v2/' in url:
                    source_count+=1
                    commit,name,line=match.groups()
                    target=UP/unquote(name)
                    if commit!=actual_commit or not target.is_file():errors.append('Invalid pinned source '+url)
                    elif line and not 1<=int(line)<=len(target.read_text(encoding='utf-8-sig').splitlines()):errors.append('Invalid source line '+url)
                continue
            if url.startswith(('#','mailto:')):continue
            local=unquote(url.split('#')[0])
            if not local:continue
            link_count+=1
            if not (p.parent/local).exists():errors.append(f'Broken link {p.relative_to(ROOT)}: {url}')
    if p.suffix=='.svg':
        try:ET.fromstring(p.read_text(encoding='utf-8'))
        except Exception as e:errors.append(f'SVG {p}: {e}')
tests=ET.parse(ROOT/'benchmark-results/pytest.xml').getroot()
suites=list(tests.iter('testsuite'))
passed=sum(int(x.attrib.get('tests',0)) for x in suites)
failures=sum(int(x.attrib.get('failures',0))+int(x.attrib.get('errors',0)) for x in suites)
if passed!=34 or failures:errors.append('Unexpected pytest result')
for name in ['pytest','quickstart','structural','parity','generative','independent','edge-checks','demo-verification','artifact-inspection']:
    p=json.loads((ROOT/f'benchmark-results/{name}-process.json').read_text())
    if p['exit_code']!=0:errors.append('Failed required run '+name)
demo=json.loads((ROOT/'benchmark-results/demo-verification.json').read_text())
if demo['page_errors'] or demo['external_requests'] or not demo['no_horizontal_overflow']:errors.append('Demo verification failed')
status=subprocess.check_output(['git','-C',str(UP),'status','--short'],text=True)
if status.strip():errors.append('Upstream tracked status not clean')
manifest={str(p.relative_to(ROOT)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
          for p in sorted(files) if p.name not in ['analysis-manifest.json','delivery-verification.json'] and p.name not in ['delivery-verification.log','delivery-verification-process.json']}
(ROOT/'sources/analysis-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
report={'required_directories':required,'deliverable_files_checked':len(files),'local_links_checked':link_count,
        'pinned_source_links_checked':source_count,'upstream_files_hash_checked':len(inventory['files']),
        'python_tests':passed,'test_errors_or_failures':failures,'upstream_git_status':status,
        'demo_verified':True,'errors':errors}
(ROOT/'benchmark-results/delivery-verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
if errors:raise SystemExit(1)
