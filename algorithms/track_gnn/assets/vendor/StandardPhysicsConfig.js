export const STANDARD_TRACK_RANGE_CELLS = 8;
export const STANDARD_DROP_SAFETY_CELLS = 2;
export const STANDARD_DROP_INTERVAL_CELLS =
    STANDARD_TRACK_RANGE_CELLS - STANDARD_DROP_SAFETY_CELLS;

export const STANDARD_PHYSICS_CONFIG = Object.freeze({
    friction: 0.2,       // 接触摩擦系数：越大越不易滑动，小球沿轨道前进时减速更明显。
    restitution: 0.02,   // 碰撞恢复系数：保持轻微碰撞响应，同时抑制接缝和弯道处的连续弹跳。
    linearDamping: 0.0005, // 线性阻尼：持续削弱小球的平移速度，越大直线运动减速越快。0.005
    angularDamping: 0.04  // 角阻尼：持续削弱小球的旋转速度，越大滚动越快停止。
});

export function configureStandardPhysicsDefaults() {
    if (typeof window === 'undefined') return;
    window.PHYSICS_DEFAULTS = {
        ...(window.PHYSICS_DEFAULTS || {}),
        ...STANDARD_PHYSICS_CONFIG
    };
}
