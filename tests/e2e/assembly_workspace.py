"""Scrollable desktop layout, coordinate controls and marble-playback checks."""
from pathlib import Path
import json
import os
import re
from playwright.sync_api import sync_playwright
from platform_browser import CHILD, ROOT, ROOT_DIR

OUT = ROOT_DIR / 'docs/test-results/current'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks, errors, layouts = [], [], []
    with sync_playwright() as p:
        executable = os.getenv('CHROMIUM_PATH') or '/usr/bin/chromium'
        browser = p.chromium.launch(executable_path=executable, headless=True, args=['--no-sandbox'])
        page = browser.new_page(viewport={'width': 1440, 'height': 900})
        page.set_default_timeout(60000)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.set_content((ROOT_DIR / 'wemove-demo.html').read_text(), timeout=120000)

        def root(expression):
            return page.evaluate(f'({ROOT}).' + expression)

        def child(expression):
            return page.evaluate('(()=>{const scope=' + CHILD + ';const {s,selectedEntry,WTrack}=scope;return scope.' + expression + ';})()')

        def check(name, condition):
            if not condition:
                raise AssertionError(name)
            checks.append(name)
            print('PASS', name, flush=True)

        root("go('assembly')")
        page.wait_for_timeout(1200)
        child("preset('cascade-cross')")
        page.wait_for_timeout(900)
        for width, height in [(1366, 768), (1440, 900), (1920, 1080)]:
            page.set_viewport_size({'width': width, 'height': height})
            child('fitView()')
            page.wait_for_timeout(600)
            run = page.get_by_test_id('run-marble').bounding_box()
            scene = page.locator('.track-scene-card .scene').bounding_box()
            scroll = page.evaluate('({top:scrollY,height:document.documentElement.scrollHeight,viewport:innerHeight})')
            layouts.append({'width': width, 'height': height, 'run_button': run, 'scene': scene, 'document': scroll})
            check(f'run button visible without document scrolling at {width}x{height}', run['y'] >= 0 and run['y'] + run['height'] < height and scroll['top'] == 0)
            check(f'3D canvas has useful height at {width}x{height}', scene['y'] > run['y'] and scene['height'] >= 300)
            check(f'assembly document supports vertical scrolling at {width}x{height}', scroll['height'] > height + 100)
            panel_modes = page.locator('.track-model-library,.track-properties').evaluate_all('(nodes)=>nodes.map(n=>getComputedStyle(n).overflowY)')
            check(f'library and editor have no nested scroll at {width}x{height}', all(v not in ['auto','scroll'] for v in panel_modes))
            page.evaluate('window.scrollTo(0,240)');page.wait_for_timeout(150)
            dock = page.get_by_test_id('run-marble').bounding_box()
            check(f'run control remains accessible after scrolling at {width}x{height}', dock['y'] >= 65 and dock['y'] < 150)
            page.evaluate('window.scrollTo(0,0)')
            page.screenshot(path=str(OUT / f'虚拟搭建_{width}x{height}.png'))

        page.set_viewport_size({'width': 1440, 'height': 900})
        page.wait_for_timeout(500)
        axes = page.locator('.track-scene-card .scene-axis-overlay')
        check('world axes are enabled by default', axes.is_visible())
        for axis in ['+X', '−X', '+Y', '−Y', '+Z', '−Z']:
            check('orientation gizmo labels ' + axis, page.locator(f'.track-scene-card .scene-axis-gizmo [data-axis="{axis}"]').count() == 1)
        orientation = axes.get_attribute('data-orientation')
        canvas = page.locator('.track-scene-card canvas')
        box = canvas.bounding_box()
        page.mouse.move(box['x'] + box['width']/2, box['y'] + box['height']/2)
        page.mouse.down()
        page.mouse.move(box['x'] + box['width']/2 + 80, box['y'] + box['height']/2 + 12, steps=10)
        page.mouse.up()
        check('axis directions follow orbit-camera rotation', axes.get_attribute('data-orientation') != orientation)
        page.get_by_role('checkbox', name='显示坐标轴').uncheck()
        check('axis visibility is switchable', not axes.is_visible())
        page.get_by_role('checkbox', name='显示坐标轴').check()
        width_before = canvas.bounding_box()['width']
        page.get_by_role('button', name='专注视图', exact=True).click()
        page.wait_for_timeout(350)
        check('focus view expands the canvas', canvas.bounding_box()['width'] > width_before + 250)
        check('focus view retains the run control', page.get_by_test_id('run-marble').is_visible())
        page.get_by_role('button', name='显示编辑面板').click()
        child('simulate()')
        child('stopReplay()')
        result = child('s.result')
        check('cross-block lower outlet is reached', result['reached'] and result['goal_event']['position_m'][2] < .031)
        check('calculation continues after terminal checkpoint', 0.05 < result['elapsed_s']-result['goal_event']['t'] <= .66)
        check('marble contacts ground after exiting the terminal channel', result['first_ground_contact']['t'] > result['goal_event']['t'])
        check('browser shares physics behavior version', result['engine_revision'] == 'marble-physics@3')
        frame = next(i for i, f in enumerate(result['trajectory']) if f['t'] >= 1.29)
        child(f's.frame={frame}')
        page.wait_for_timeout(350)
        page.screenshot(path=str(OUT / '十字终点_继续下行.png'))
        frame = next(i for i, f in enumerate(result['trajectory']) if f['t'] >= 1.38)
        child(f's.frame={frame}')
        page.wait_for_timeout(350)
        page.screenshot(path=str(OUT / '终点侧孔_自由下落.png'))
        child('s.playbackRate=0.5');child('s.frame=4')
        page.get_by_role('button', name='继续回放', exact=True).click()
        page.wait_for_timeout(300)
        check('playback resumes from the selected frame', child('s.frame') > 4)
        page.get_by_role('button', name='暂停回放', exact=True).click(no_wait_after=True)
        paused = child('s.frame')
        page.wait_for_timeout(200)
        check('pause holds the chosen simulation time', child('s.frame') == paused)
        check('replay time includes the full post-goal duration', page.locator('.track-playback-time').inner_text().endswith('/ '+format(result['elapsed_s'],'.2f')+' s'))
        (OUT / 'terminal-cross-simulation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))

        # Populate the linked workspaces so label checks include dynamic task data.
        root('demoFlow()')
        root("s.toast=''")
        for route in ['dashboard','projects','assets','design','textures','assembly','perception','grasp','robot','benchmarks','jobs','rules','settings']:
            root(f'go({json.dumps(route)})')
            page.wait_for_timeout(400)
            text = page.locator('#app').inner_text()
            check('interface labels are clean in ' + route, not re.search(r'MVP|mock|本地演示|所有结果保留版本和执行模式|真实能力与演示能力', text, re.I))
        root("go('jobs')")
        page.evaluate(f'(()=>{{const vm={ROOT};vm.showTask(vm.s.jobs[0]);}})()')
        page.wait_for_timeout(300)
        check('task drawer uses human-readable labels', not re.search(r'MVP|mock|本地演示', page.locator('.job-drawer').inner_text(), re.I))
        root('s.showJob=false')
        root("go('robot')")
        check('hardware connection state remains explicit', '未接入' in page.locator('#app').inner_text())
        root("go('dashboard')")
        page.screenshot(path=str(OUT / '平台总览.png'))
        check('zero JavaScript errors', not errors)
        report = {'checks_passed': len(checks), 'checks': checks, 'errors': errors, 'viewports': layouts,
                  'browser': browser.version, 'renderer': 'CPU fallback', 'load': 'inline standalone HTML'}
        (OUT / 'workspace-browser.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({'checks_passed': len(checks), 'errors': errors}), flush=True)
        browser.close()


if __name__ == '__main__':
    main()
