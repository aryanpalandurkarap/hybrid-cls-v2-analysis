"""Read every tracked artifact, validate formats and preserve author receipts."""
import ast
import hashlib
import importlib.metadata
import json
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
UP=ROOT.parent/'hybrid-cls-v2-upstream'
OUT=ROOT/'sources'
records=[]
files=subprocess.check_output(['git','-C',str(UP),'ls-files'],text=True).splitlines()
for name in files:
    p=UP/name
    data=p.read_bytes()
    record={'file':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    if p.suffix=='.png':
        assert data[:8]==b'\x89PNG\r\n\x1a\n'
        record.update(kind='png',width=struct.unpack('>I',data[16:20])[0],height=struct.unpack('>I',data[20:24])[0])
    elif p.suffix=='.pdf':
        pdf=PdfReader(p)
        text='\n'.join(page.extract_text() or '' for page in pdf.pages)
        record.update(kind='pdf',pages=len(pdf.pages),extracted_characters=len(text))
        outname='root-paper-extracted.txt' if name=='paper.pdf' else 'nested-paper-extracted.txt'
        (OUT/outname).write_text(text,encoding='utf-8')
    else:
        text=data.decode('utf-8-sig')
        record.update(kind='text',lines=len(text.splitlines()))
        if p.suffix=='.py':
            tree=ast.parse(text)
            record['python_ast_valid']=True
            record['import_roots']=sorted({x.module.split('.')[0] for x in ast.walk(tree) if isinstance(x,ast.ImportFrom) and x.module} |
                                          {a.name.split('.')[0] for x in ast.walk(tree) if isinstance(x,ast.Import) for a in x.names})
            record['assert_count']=sum(isinstance(x,ast.Assert) for x in ast.walk(tree))
        elif p.suffix=='.json':
            obj=json.loads(text)
            record['json_top_keys']=list(obj)
        elif p.suffix=='.svg':
            svg=ET.fromstring(text)
            record.update(kind='svg',viewbox=svg.attrib.get('viewBox'),
                          text_labels=[''.join(t.itertext()) for t in svg.iter() if t.tag.endswith('}text')])
        elif p.suffix=='.md':
            record['headings']=re.findall(r'^#{1,6}\s+(.+)',text,re.M)
        elif p.suffix=='.toml':
            import tomllib
            record['toml_valid']=isinstance(tomllib.loads(text),dict)
    records.append(record)
tex=(UP/'paper/paper.tex').read_text()
bib=(UP/'paper/references.bib').read_text()
opens=re.findall(r'\\begin\{([^}]+)\}',tex)
closes=re.findall(r'\\end\{([^}]+)\}',tex)
cites={k.strip() for m in re.findall(r'\\cite[a-zA-Z]*\{([^}]+)\}',tex) for k in m.split(',')}
entries=set(re.findall(r'@\w+\{([^,\s]+),',bib))
report={'files':records,'file_count':len(records),'python_files':sum(x['file'].endswith('.py') for x in records),
        'paper_checks':{'begin_end_multisets_match':sorted(opens)==sorted(closes),
                        'missing_bibtex_keys':sorted(cites-entries),'cited_keys':len(cites),
                        'bibtex_entries':len(entries),'compiled_pdfs_identical':(UP/'paper.pdf').read_bytes()==(UP/'paper/paper.pdf').read_bytes()},
        'tool_availability':{tool:shutil.which(tool) for tool in ['cargo','rustc','pdflatex','bibtex','rsvg-convert']},
        'upstream_git_status':subprocess.check_output(['git','-C',str(UP),'status','--short'],text=True)}
assert report['paper_checks']['begin_end_multisets_match'] and not report['paper_checks']['missing_bibtex_keys']
(OUT/'inspection-coverage.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
author=OUT/'author-reported'
author.mkdir(exist_ok=True)
for p in (UP/'benchmarks/results').glob('*.json'):shutil.copyfile(p,author/p.name)
shutil.copyfile(UP/'LICENSE',author/'UPSTREAM-LICENSE.txt')
dependencies={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
(ROOT/'experiments/requirements-tooling-lock.txt').write_text('\n'.join(f'{k}=={v}' for k,v in sorted(dependencies.items()))+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))
