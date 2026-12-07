"""Serve the installed pose ensemble with one verified class of catch transition."""
import math
import rendered_pose3d_features_v1 as features
from serve_rendered_pose3d_boundary_v1 import roundoff_static_check
from serve_rendered_pose3d_offline_v1 import main


def reuse_drop_check(state):
    try:
        return roundoff_static_check(state)
    except ValueError as error:
        if str(error) != 'disconnected ordered ports':
            raise

    visits = state['visits']
    placed = {body['id']: body for body in state['entities']}
    gaps = []
    tolerance = 0.000020000001
    for i, (prior, following) in enumerate(zip(visits, visits[1:]), 1):
        departure, arrival = prior['output'], following['input']
        if departure is None or any(a != -b for a, b in zip(departure['normal'], arrival['normal'])):
            raise ValueError('disconnected ordered ports')
        origin, target = departure['position_mm'], arrival['position_mm']
        if math.dist(origin, target) <= tolerance:
            continue
        nx, ny, nz = departure['normal']
        dx, dy, dz = (b-a for a, b in zip(origin, target))
        forward = nx*dx + ny*dy
        source, receiver = placed[prior['entityId']], placed[following['entityId']]
        if (nz != 0 or abs(origin[2]-96) > tolerance or abs(dz+48) > tolerance
                or abs(nx*dy-ny*dx) > tolerance or min(abs(forward), abs(forward-48)) > tolerance
                or source['center_mm'][2] != 120 or receiver['center_mm'][2] != 24
                or not any(v['entityId'] == prior['entityId'] for v in visits[:i-1])):
            raise ValueError('unsupported catch after a repeated high block')
        gaps.append(i)
    if len(gaps) != 1:
        raise ValueError('expected one registered catch')
    i = gaps[0]
    roundoff_static_check({**state, 'visits': visits[:i]})
    roundoff_static_check({**state, 'visits': visits[i:]})
    return placed


if __name__ == '__main__':
    features.static_check = reuse_drop_check
    main()
