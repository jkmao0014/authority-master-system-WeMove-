# Third-party notices

The project includes the Vue.js 3.5.13 production browser distribution at `apps/web/public/vendor/vue.global.prod.js`. Its original license banner is retained. The same bytes are embedded in the standalone HTML. No font files are distributed.

## Vue.js — MIT License

Copyright (c) 2018-present, Yuxi (Evan) You and Vue contributors.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Python dependencies and container images are referenced, not bundled; retain their upstream licenses in deployments. 


## Supplied model and encoding resources

The GLB model files, source-derived point tables, curve parameters and encoding functions originate from the user-provided `积木轨道生成网站.zip`. Original model bytes and their SHA-256 hashes are retained. This delivery does not assign a new license to those resources. Redistribution requires permission from the applicable rights holders.

The supplied Three.js license is retained in `reference_data/THREE-LICENSE.txt`; the source-derived calculation tables were extracted using that runtime.

## Rapier

`apps/web/public/vendor/rapier.mjs` is the supplied Rapier 0.14.0 JavaScript/WASM distribution. Its upstream project is dimforge/rapier.js. `marble-sim.mjs` is the platform adapter. Deployment and redistribution must retain the upstream distribution's license and notices.
