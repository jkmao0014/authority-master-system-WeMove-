"""Inline-browser interaction checks for the complete desktop application."""
from pathlib import Path
import json
import os
from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parents[2]
OUT = ROOT_DIR / 'docs/test-results/current'
ROOT = "document.querySelector('#app')._vnode.component.setupState"
CHILD = """(()=>{function find(v){if(!v)return null;if(v.component){if(v.component.setupState?.s?.scheme)return v.component.setupState;const r=find(v.component.subTree);if(r)return r;}if(Array.isArray(v.children))for(const c of v.children){const r=find(c);if(r)return r;}return null}return find(document.querySelector('#app')._vnode)})()"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks, errors = [], []
    with sync_playwright() as p:
        executable = os.getenv('CHROMIUM_PATH') or ('/usr/bin/chromium' if Path('/usr/bin/chromium').exists() else None)
        browser = p.chromium.launch(executable_path=executable, headless=True, args=['--no-sandbox'])
        page = browser.new_page(viewport={'width': 1600, 'height': 1180})
        page.set_default_timeout(120000)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('dialog', lambda dialog: dialog.accept())
        page.set_content((ROOT_DIR / 'wemove-demo.html').read_text(), timeout=120000)
        page.wait_for_timeout(700)

        def root(expression):
            return page.evaluate(f'({ROOT}).' + expression)

        def child(expression):
            return page.evaluate('(()=>{const scope=' + CHILD + ';const {s,selectedEntry,WTrack}=scope;return scope.' + expression + ';})()')

        def navigate(route):
            root(f'go({json.dumps(route)})')
            page.wait_for_timeout(650)

        def check(name, condition):
            if not condition:
                raise AssertionError(name)
            checks.append(name)
            print('PASS', name, flush=True)

        check('institute name is visible', '浙江工业大学数学与智能应用研究院' in page.locator('#app').text_content())
        check('workspace branding is modular Sim2Real', page.get_by_text('模块化 Sim2Real', exact=True).count() > 0)
        check('user is Chen', page.get_by_text('Chen', exact=True).count() > 0)
        navigate('design')
        page.wait_for_timeout(1800)
        check('full body keeps native indices 0 through 126', child('pointIndices') == list(range(127)))
        check('default view includes every face', child('s.sourceFace') == 'all')
        check('source sample y1F is intact', child('sourceLegacy') == 'y1F')
        check('numeric code is intact', child('sourceNumeric') == '0190020100110002392243')
        child("s.sourceFace='z+'"); page.wait_for_timeout(500)
        check('face filtering never removes 3D indices', child('pointIndices.length') == 127)
        check('face list can be filtered independently', 0 < child('facePoints.length') < 127)
        child("s.sourceFace='all'"); page.wait_for_timeout(500)
        check('shared edges have 36 coordinate pairs', child('pointStats.shared_edge_groups') == 36)
        check('there are twelve shared edges', child('pointStats.shared_edges.length') == 12)
        check('special source point 126 is retained', child('pointStats.special_indices') == [126])
        check('scene renders all 127 point markers', page.locator('.scene').first.get_attribute('data-point-count') == '127')
        check('geometry rendering succeeds', page.locator('.scene').first.get_attribute('data-error') is None)
        page.screenshot(path=str(OUT / '全部原生索引.png'), full_page=True)
        page.get_by_role('button', name='原生索引表 · 127').click()
        check('native coordinate table has all 127 rows', page.locator('[data-native-index]').count() == 127)
        check('native table includes index 126', page.locator('[data-native-index="126"]').count() == 1)
        page.screenshot(path=str(OUT / '原生点坐标表.png'), full_page=True)
        child('s.pointInfoOpen=false')
        source_scheme = child('s.scheme')
        child("s.sourceName='通用直轨测试条目'")
        page.get_by_role('button', name='保存到积木中心', exact=True).click()
        page.get_by_role('heading', name='积木中心', exact=True).wait_for()
        page.wait_for_timeout(750)
        check('design saves into block center', page.get_by_role('heading', name='积木中心', exact=True).count() == 1)
        check('new block increases center to 104 entries', child('activeCenter.length') == 104)
        check('design does not change assembly', child('s.scheme') == source_scheme)
        child('editCenter(selectedEntry)')
        child("s.centerName='通用直轨参数定义'")
        child('saveCenterMetadata()')
        check('block metadata is editable', child('selectedEntry.name') == '通用直轨参数定义')
        child('setArchived(selectedEntry,true)')
        check('block is archived without losing the resource', child('activeCenter.length') == 103)
        child("setArchived(s.centerEntries.find(e=>e.name==='通用直轨参数定义'),false)")
        check('block can be restored', child('activeCenter.length') == 104)
        navigate('assembly')
        check('eight built-in editable schemes are available', child('s.library.filter(e=>e.builtin).length') == 8)
        child("preset('empty')")
        child("addModel(WTrack.model('base/base'))")
        child("s.direction='z+'"); child("addModel(WTrack.model('base/base'))")
        check('upper attachment creates two layers', child('layers.length') == 2)
        check('upper attachment is flat and exactly 48mm apart', abs(child('s.scheme.instances[1].position_m[2]-s.scheme.instances[0].position_m[2]') - .048) < 1e-9)
        check('all positions are integer millimeters', page.evaluate(f'({CHILD}).s.scheme.instances.every(i=>i.position_m.every(v=>Math.abs(v*1000-Math.round(v*1000))<1e-7))'))
        before = child('s.scheme')
        child('rotateBlock(2,1)')
        check('per-block rotation changes its quaternion', child('s.scheme.instances[1].quaternion_xyzw') != before['instances'][1]['quaternion_xyzw'])
        child('undo()')
        check('undo restores exact placement', child('s.scheme') == before)
        child("preset('cascade')")
        check('cascade contains three levels', child('layers.length') == 3)
        check('disconnected graph does not prevent physics', not child('check.connected') and child('readiness.ready'))
        scheme = child('s.scheme')
        child('s.json=' + json.dumps(json.dumps(scheme, ensure_ascii=False)))
        child('importJSON()')
        check('JSON round trip preserves multi-level scheme', child('s.scheme') == scheme)
        child("s.json='{}'"); child('importJSON()')
        check('invalid JSON does not overwrite the draft', child('s.scheme') == scheme and bool(child('s.jsonError')))
        child('saveScheme()')
        check('scheme saves as a separate editable library entry', child('s.library.filter(e=>!e.builtin).length') >= 1)
        child('simulate()')
        check('mesh physics reaches cascade destination', child('s.result.reached') is True)
        check('cascade has two dynamic free flights', child("s.result.transitions.filter(t=>t.kind==='free_flight').length") >= 2)
        check('replay contains computed trajectory samples', child('s.result.trajectory.length') > 20)
        child('stopReplay()'); child('s.frame=0')
        page.screenshot(path=str(OUT / '多层虚拟搭建.png'), full_page=True)
        (OUT / 'cascade-browser-result.json').write_text(json.dumps(child('s.result'), ensure_ascii=False, indent=2))
        child("preset('gap')"); child('simulate()')
        check('gap permits simulation without fabricating success', child('s.result.reached') is False and child('s.result.trajectory.length') > 10)
        child('stopReplay()')
        child("preset('stationary')"); child('simulate()')
        check('horizontal stationary ball does not receive hidden propulsion', child('s.result.reached') is False)
        child('stopReplay()')
        for route in ['dashboard', 'projects', 'assets', 'textures', 'perception', 'grasp', 'robot', 'benchmarks', 'jobs', 'rules', 'settings']:
            navigate(route)
            check('module renders: ' + route, bool(page.locator('#app').inner_text()))
        check('zero JavaScript errors', not errors)
        report = {'checks_passed': len(checks), 'checks': checks, 'errors': errors, 'browser': browser.version,
                  'load': 'inline DOM from standalone build', 'renderer': 'CPU fallback', 'gpu_verified': False,
                  'http_navigation_verified': False}
        (OUT / 'browser.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps(report, ensure_ascii=False), flush=True)
        browser.close()


if __name__ == '__main__':
    main()
