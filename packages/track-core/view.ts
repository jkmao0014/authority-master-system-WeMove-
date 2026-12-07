namespace WTrack {
    export interface ScreenAxis { name: 'X' | 'Y' | 'Z'; x: number; y: number; depth: number }

    /** Orthographic orientation of the world basis in the orbit camera's screen plane. */
    export function screenAxes(rotation: number, pitch: number): ScreenAxis[] {
        const back: V = [Math.sin(rotation) * Math.cos(pitch), Math.sin(pitch), Math.cos(rotation) * Math.cos(pitch)];
        const right = WGeo.unit(WGeo.cross([0, 1, 0], back));
        const up = WGeo.cross(back, right);
        const axes: V[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        return axes.map((axis, i) => {
            const v = WGeo.localToViewer(axis);
            return { name: (['X', 'Y', 'Z'] as const)[i], x: WGeo.dot(right, v), y: -WGeo.dot(up, v), depth: WGeo.dot(back, v) };
        });
    }
}
