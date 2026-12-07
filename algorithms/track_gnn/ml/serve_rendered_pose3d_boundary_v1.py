"""Keep feature values unchanged while accepting roundoff at the port-distance limit."""
import math
import rendered_pose3d_features_v1 as features
from serve_rendered_pose3d_offline_v1 import main


original_static_check = features.static_check
PORT_TOLERANCE_MM = 0.00002
ROUNDOFF_TOLERANCE_MM = 1e-12


def roundoff_static_check(state):
    try:
        return original_static_check(state)
    except ValueError as error:
        if str(error) != 'disconnected ordered ports':
            raise
    # The original checker already validated task, bodies and stock before
    # reaching the visit loop. Complete every visit check after its early exit.
    by_id = {body['id']: body for body in state['entities']}
    for index, visit in enumerate(state['visits']):
        features.visit_check(visit, by_id)
        if not index:
            continue
        output = state['visits'][index - 1]['output']
        input_port = visit['input']
        if output is None or any(x != -y for x, y in zip(output['normal'], input_port['normal'])):
            raise ValueError('disconnected ordered ports')
        gap = math.dist(output['position_mm'], input_port['position_mm'])
        if gap > PORT_TOLERANCE_MM and not math.isclose(
            gap, PORT_TOLERANCE_MM, rel_tol=0, abs_tol=ROUNDOFF_TOLERANCE_MM
        ):
            raise ValueError('disconnected ordered ports')
    return by_id


if __name__ == '__main__':
    features.static_check = roundoff_static_check
    main()
