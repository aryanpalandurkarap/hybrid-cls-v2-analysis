"""Run inspected CPU entry points with raw output and sampled process RSS.

No upstream files are modified. PYTHONPATH points at the pinned sibling checkout.
Run this file using .venv/Scripts/python.exe. See README.md in this directory.
"""
import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / 'hybrid-cls-v2-upstream'
OUT = ROOT / 'benchmark-results'
OUT.mkdir(exist_ok=True)
(OUT / 'logs').mkdir(exist_ok=True)
ENV = dict(os.environ, PYTHONPATH=str(UP), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
           PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')


def run(name, args, cwd=UP, timeout=1200):
    log = OUT / 'logs' / f'{name}.log'
    print(f'START {name}', flush=True)
    began = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.perf_counter()
    peak = 0
    samples = 0
    timed_out = False
    with log.open('w', encoding='utf-8') as f:
        f.write(f'command: {json.dumps(args)}\ncwd: {cwd}\nstarted_utc: {began}\n\n')
        f.flush()
        p = subprocess.Popen(args, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        proc = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                procs = [proc] + proc.children(recursive=True)
                rss = sum(x.memory_info().rss for x in procs if x.is_running())
                peak = max(peak, rss)
                samples += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if time.perf_counter() - t0 > timeout:
                timed_out = True
                for child in proc.children(recursive=True):
                    child.kill()
                p.kill()
                break
            time.sleep(.05)
        code = p.wait()
    rec = {'name': name, 'command': args, 'cwd': str(cwd), 'started_utc': began,
           'exit_code': code, 'wall_seconds': time.perf_counter()-t0,
           'sampled_peak_tree_rss_bytes': peak, 'rss_samples': samples,
           'sample_interval_seconds': .05, 'timed_out': timed_out,
           'log': str(log.relative_to(ROOT))}
    (OUT / f'{name}-process.json').write_text(json.dumps(rec, indent=2), encoding='utf-8')
    print(f"END {name}: exit={code}, wall={rec['wall_seconds']:.3f}s, sampled peak RSS={peak/2**20:.1f} MiB", flush=True)
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', nargs='*')
    opts = parser.parse_args()
    environment = {'platform': platform.platform(), 'python': sys.version,
                   'executable': sys.executable, 'cpu_count_logical': psutil.cpu_count(),
                   'cpu_count_physical': psutil.cpu_count(logical=False),
                   'ram_total_bytes': psutil.virtual_memory().total,
                   'packages': {x.metadata['Name']: x.version for x in importlib.metadata.distributions()},
                   'environment_overrides': {k: ENV[k] for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTEST_DISABLE_PLUGIN_AUTOLOAD']},
                   'upstream_commit': subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()}
    (OUT / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    (ROOT / 'experiments' / 'requirements-lock.txt').write_text('\n'.join(f'{k}=={v}' for k,v in sorted(environment['packages'].items()))+'\n', encoding='utf-8')
    py = sys.executable
    jobs = [
        ('pytest', [py,'-m','pytest','-v','--durations=12','--junitxml='+str(OUT/'pytest.xml')]),
        ('quickstart', [py,'examples/quickstart_o1_memory.py']),
        ('structural', [py,'benchmarks/reproduce_o1_kvcache.py','--mode','dry-run','--lengths','4096,16384,65536,131072','--output',str(OUT/'structural.json')]),
        ('parity', [py,'benchmarks/eval_generative_parity.py','--mode','dry-run','--context-length','4096','--output',str(OUT/'parity.json')]),
        ('generative', [py,'benchmarks/bench_generative_suite.py','--mode','dry-run','--output',str(OUT/'generative.json')]),
        ('independent', [py,str(ROOT/'experiments'/'independent_checks.py')]),
    ]
    for name, cmd in jobs:
        if opts.only is None or name in opts.only:
            run(name, cmd)

if __name__ == '__main__':
    main()
