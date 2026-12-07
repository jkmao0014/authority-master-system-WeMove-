"""Static validation shared by natural-drop training and online inference."""
import math
from serve_rendered_pose3d_boundary_v1 import PORT_TOLERANCE_MM, ROUNDOFF_TOLERANCE_MM, roundoff_static_check


def drop_check(state):
    """Validate one native upper-to-lower natural drop using planned ports only."""
    visits = state['visits']
    entities = {entity['id']: entity for entity in state['entities']}
    splits = []
    tolerance = PORT_TOLERANCE_MM + ROUNDOFF_TOLERANCE_MM
    for index, visit in enumerate(visits[1:], 1):
        last = visits[index - 1]
        output, inlet = last['output'], visit['input']
        if output is None:
            raise ValueError('terminal must be the last visit')
        normal = output['normal']
        opposite = all(a == -b for a, b in zip(normal, inlet['normal']))
        pa, pb = output['position_mm'], inlet['position_mm']
        if opposite and math.dist(pa, pb) <= tolerance:
            continue
        delta = [b - a for a, b in zip(pa, pb)]
        distance = sum(delta[i] * normal[i] for i in range(2))
        if (not opposite or normal[2] != 0 or abs(pa[2] - 96) > tolerance or abs(pb[2] - 48) > tolerance
                or not any(abs(distance - gap) <= tolerance for gap in (0, 48))
                or any(abs(delta[i] - normal[i] * distance) > tolerance for i in range(2))
                or entities[last['entityId']]['center_mm'][2] != 72
                or entities[visit['entityId']]['center_mm'][2] != 24):
            raise ValueError('unsupported ordered-port gap')
        splits.append(index)
    if not splits:
        return roundoff_static_check(state)
    if len(splits) != 1:
        raise ValueError('expected a single natural drop')
    index = splits[0]
    for segment in (visits[:index], visits[index:]):
        roundoff_static_check({**state, 'visits': segment})
    return entities

