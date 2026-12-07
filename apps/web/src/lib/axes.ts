namespace WUI {
    /** Camera-relative world orientation and projected world-origin axes. */
    export class AxisOverlay {
        private readonly root: HTMLDivElement;
        private readonly world: SVGSVGElement;
        private readonly dial: SVGSVGElement;
        private readonly colors = { X: '#c85154', Y: '#348465', Z: '#4776c7' };

        constructor(host: HTMLElement) {
            this.root = document.createElement('div');
            this.root.className = 'scene-axis-overlay';
            this.root.setAttribute('role', 'img');
            this.root.setAttribute('aria-label', '世界坐标方向：X、Y 为水平轴，Z 向上；正负方向随视角更新');
            this.world = this.element('svg', { class: 'scene-world-axes', 'aria-hidden': 'true' });
            this.dial = this.element('svg', { class: 'scene-axis-gizmo', viewBox: '0 0 144 150', 'aria-hidden': 'true' });
            this.root.append(this.world, this.dial);
            host.appendChild(this.root);
            this.root.hidden = true;
        }

        private element<K extends keyof SVGElementTagNameMap>(tag: K, attributes: Record<string, string>): SVGElementTagNameMap[K] {
            const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
            for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
            return el;
        }

        private arrow(svg: SVGSVGElement, start: number[], end: number[], color: string, label: string, dashed = false): void {
            const dx = end[0] - start[0], dy = end[1] - start[1], length = Math.hypot(dx, dy);
            if (length < 2) return;
            const ux = dx / length, uy = dy / length;
            const group = this.element('g', { 'data-axis': label, opacity: dashed ? '.55' : '1' });
            group.append(this.element('line', { x1: String(start[0]), y1: String(start[1]), x2: String(end[0]), y2: String(end[1]), stroke: color, 'stroke-width': dashed ? '1.3' : '2', 'stroke-dasharray': dashed ? '3 3' : 'none' }));
            if (!dashed) group.append(this.element('polygon', { points: `${end[0]},${end[1]} ${end[0] - ux * 6 - uy * 3},${end[1] - uy * 6 + ux * 3} ${end[0] - ux * 6 + uy * 3},${end[1] - uy * 6 - ux * 3}`, fill: color }));
            const text = this.element('text', { x: String(end[0] + ux * 12), y: String(end[1] + uy * 12 + 3), fill: color, 'text-anchor': 'middle', 'font-size': '10', 'font-weight': dashed ? '500' : '700' });
            text.textContent = label;
            group.append(text);
            svg.append(group);
        }

        draw(show: boolean, rotation: number, pitch: number, width: number, height: number,
             project: (point: WCode.Vec3) => [number, number, number]): void {
            this.root.hidden = !show;
            if (!show) return;
            this.dial.replaceChildren();
            this.world.replaceChildren();
            this.world.setAttribute('viewBox', `0 0 ${width} ${height}`);
            this.dial.append(this.element('rect', { x: '1', y: '1', width: '142', height: '148', rx: '14', fill: '#ffffffeb', stroke: '#e9e3ef' }));
            const directions = WTrack.screenAxes(rotation, pitch);
            const strokes = directions.flatMap(axis => [-1, 1].map(sign => ({ ...axis, sign, sort: axis.depth * sign })));
            strokes.sort((a, b) => a.sort - b.sort);
            for (const axis of strokes) {
                this.arrow(this.dial, [72, 67], [72 + axis.x * axis.sign * 37, 67 + axis.y * axis.sign * 37],
                    this.colors[axis.name], (axis.sign > 0 ? '+' : '−') + axis.name, axis.sign < 0);
            }
            this.dial.append(this.element('circle', { cx: '72', cy: '67', r: '3.5', fill: '#80718b' }));
            const label = this.element('text', { x: '72', y: '136', 'text-anchor': 'middle', fill: '#796f83', 'font-size': '9' });
            label.textContent = '世界坐标 · Z 向上';
            this.dial.append(label);
            this.root.dataset.orientation = JSON.stringify(directions);

            const origin = project([0, 0, 0]);
            if (!origin.every(Number.isFinite) || origin[0] < 12 || origin[0] > width - 12 || origin[1] < 12 || origin[1] > height - 12) return;
            for (let i = 0; i < 3; i++) {
                const point: WCode.Vec3 = [0, 0, 0]; point[i] = .048;
                const end = project(point);
                if (end.every(Number.isFinite)) this.arrow(this.world, origin, end, this.colors[directions[i].name], '+' + directions[i].name);
            }
            const marker = this.element('text', { x: String(origin[0] - 8), y: String(origin[1] + 14), fill: '#7b7185', 'font-size': '10' });
            marker.textContent = 'O';
            this.world.append(marker);
        }
        dispose(): void { this.root.remove(); }
    }
}
