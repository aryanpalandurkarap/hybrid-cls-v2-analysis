"""Verify the offline HTML in installed Chrome, including interaction and mobile layout."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
errors=[]
requests=[]
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    context=browser.new_context(viewport={'width':1280,'height':1000},color_scheme='dark')
    page=context.new_page()
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:requests.append(r.url))
    page.goto((ROOT/'interactive-demo/index.html').as_uri())
    assert page.locator('#kvValue').inner_text()=='1.25 GiB'
    assert page.locator('#ratioValue').inner_text()=='40.00×'
    page.select_option('#model','reference')
    page.select_option('#bits','16')
    assert page.locator('#kvValue').inner_text()=='32.00 GiB'
    assert page.locator('#ratioValue').inner_text()=='1024.00×'
    page.locator('#length').fill('12')
    page.locator('#length').dispatch_event('input')
    assert page.locator('#kvValue').inner_text()=='1.00 GiB'
    page.locator('[data-stage="3"]').click()
    assert page.locator('#stageTitle').inner_text()=='Check for spill'
    assert page.locator('[data-stage="3"]').get_attribute('aria-pressed')=='true'
    source=json.loads((ROOT/'benchmark-results/independent.json').read_text())['memory_comparison']
    actual=page.evaluate('window.memoryLab.measured')
    for s,a in zip(source,actual):
        assert s['length_tokens']==a['length']
        assert s['register_tensor_bytes']==a['cold']
        assert s['session_all_tensor_bytes']==a['warm']
        assert s['full_resident_cache_tensor_bytes']==a['full']
    for i in range(4):
        page.locator(f'[data-stage="{i}"]').click()
        assert page.locator('#stageText').inner_text()
    page.select_option('#model','hybrid')
    page.select_option('#bits','8')
    page.locator('#length').fill('17')
    page.locator('#length').dispatch_event('input')
    page.locator('[data-stage="0"]').click()
    page.screenshot(path=str(ROOT/'diagrams/demo-desktop.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    page.emulate_media(color_scheme='light')
    no_overflow=page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert no_overflow
    page.locator('[data-stage="2"]').click()
    assert page.locator('#stageTitle').inner_text()=='Keep exact spans'
    page.screenshot(path=str(ROOT/'diagrams/demo-mobile.png'),full_page=True)
    result={'browser':'Installed Chrome, headless Playwright','title':page.title(),
        'default_formula_kv_bytes':2*10*4*128*131072,
        'reference_formula_kv_bytes':2*64*8*128*131072*2,
        'formula_controls_passed':True,'stage_controls_passed':True,'measured_data_match':True,
        'mobile_width':390,'no_horizontal_overflow':no_overflow,'page_errors':errors,
        'external_requests':[r for r in requests if r.startswith(('https:','http:'))]}
    assert not errors and not result['external_requests']
    (ROOT/'benchmark-results/demo-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    browser.close()
