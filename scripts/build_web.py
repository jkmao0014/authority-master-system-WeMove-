"""Offline-reproducible browser build. Requires the TypeScript compiler (tsc).
The vendored Vue 3 runtime is retained with its MIT notice. No CDN is needed.
"""
from pathlib import Path
import subprocess,json,shutil,base64,gzip,sys,hashlib
UI_ONLY='--ui-only' in sys.argv
ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'apps/web';SRC=WEB/'src';OUT=WEB/'public';OUT.mkdir(exist_ok=True)
core=[ROOT/p for p in ['packages/block-code-ts/codec.ts','packages/block-code-ts/rule.ts','packages/block-geometry/geometry.ts','packages/block-code-ts/exchange.ts','packages/source-code/codec.ts','packages/source-code/rules.ts','packages/track-core/core.ts','packages/track-core/catalog.ts','packages/track-core/placement.ts','packages/track-core/examples.ts','packages/track-core/center.ts','packages/track-core/view.ts','packages/track-core/kits.ts','packages/source-code/points.ts']]
compiled=ROOT/'packages/compiled';compiled.mkdir(exist_ok=True)
if not UI_ONLY:shutil.copy(ROOT/'packages/marble-physics/simulate.mjs',OUT/'vendor/marble-sim.mjs')
compiler=ROOT/'node_modules'/'.bin'/('tsc.cmd' if __import__('os').name=='nt' else 'tsc')
TSC=str(compiler) if compiler.exists() else shutil.which('tsc')
if not TSC:
 raise SystemExit('TypeScript 5.8.3 is required for a source build. Run npm ci first.')
def compile(files,dest):
 subprocess.run([TSC,'--target','ES2022','--module','none','--strict','--lib','ES2022,DOM','--skipLibCheck','--outFile',str(dest),*[str(p) for p in files]],check=True,cwd=ROOT)
if not UI_ONLY:
 compile(core,compiled/'core.js')
 (compiled/'core.cjs').write_text((compiled/'core.js').read_text()+'\nmodule.exports={WCode,WGeo,WExchange,WSource,WTrack};\n')
(SRC/'worker-source.ts').write_text('namespace WUI {export const WORKER_SOURCE='+json.dumps((compiled/'core.js').read_text())+';}\n')
(SRC/'template.ts').write_text('namespace WUI {export const TEMPLATE='+json.dumps((SRC/'template.html').read_text(),ensure_ascii=False)+';}\n')
(SRC/'track-template.ts').write_text('namespace WUI {export const TRACK_TEMPLATE='+json.dumps((SRC/'track-template.html').read_text(),ensure_ascii=False)+';}\n')
(SRC/'mount.ts').write_text('WUI.mount();\n')
compile([SRC/'runtime.d.ts',*core,SRC/'worker-source.ts',SRC/'lib/resources.ts',SRC/'lib/axes.ts',SRC/'lib/interaction.ts',SRC/'lib/viewer.ts',SRC/'training-browser.ts',SRC/'track-template.ts',SRC/'template.ts',SRC/'app.ts'],OUT/'app.js')
controller=SRC/'track-ui.js'
subprocess.run(['node','--check',str(controller)],check=True)
with (OUT/'app.js').open('a') as bundle:
 bundle.write('\n'+controller.read_text()+'\nWUI.mount();\n')
shutil.copy(SRC/'style.css',OUT/'style.css')
header='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#795acc"><title>浙江工业大学数学与智能应用研究院 · 模块化 Sim2Real 平台</title>'
body='<div id="app"></div><noscript>此平台需要启用 JavaScript。</noscript>'
app_version=hashlib.sha256((OUT/'app.js').read_bytes()).hexdigest()[:16]
style_version=hashlib.sha256((OUT/'style.css').read_bytes()).hexdigest()[:16]
(OUT/'index.html').write_text(header+f'<link rel="stylesheet" href="style.css?v={style_version}"></head><body>'+body+'<script src="vendor/vue.global.prod.js"></script><script>window.WEMOVE_API_BASE="";</script>'+f'<script src="app.js?v={app_version}"></script></body></html>')
vue=(OUT/'vendor/vue.global.prod.js').read_text()
resources={p.relative_to(OUT).as_posix():('gzip:' + base64.b64encode(gzip.compress(p.read_bytes(),mtime=0)).decode('ascii') if p.suffix=='.bin' else base64.b64encode(p.read_bytes()).decode('ascii')) for p in sorted((OUT/'catalog').glob('*')) if p.suffix in ['.bin','.png']}
for name in ['vendor/rapier.mjs','vendor/marble-sim.mjs']:
 resources[name]='gzip:'+base64.b64encode(gzip.compress((OUT/name).read_bytes(),mtime=0)).decode('ascii')
bootstrap='<script>window.WEMOVE_RESOURCES='+json.dumps(resources,separators=(',',':'))+';</script>'
html=header+'<style>'+(SRC/'style.css').read_text()+'</style></head><body>'+body+bootstrap+'<script>'+vue.replace('</script','<\\/script')+'</script><script>'+(OUT/'app.js').read_text().replace('</script','<\\/script')+'</script></body></html>'
(ROOT/'wemove-demo.html').write_text(html)
print('Built',len(html.encode()),'bytes standalone; no CDN / no network dependencies')
