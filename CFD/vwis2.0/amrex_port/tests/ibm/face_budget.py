"""Local pressure and opening diagnostics for the first cylinder mask switch."""
import math

from cylinder_audit import H, NZ, PERIOD, RADIUS, SIDES, polygon_mask
from load_audit import require


def aperture(i, j, direction, sign, position):
    """Open fraction of a fixed Cartesian face, using polygon half-planes."""
    # Parameterize the segment by distance along its tangent. Each outward
    # normal cuts either the lower or upper end of the blocked interval.
    origin = [-2+i*H, -2+j*H-position]
    if sign > 0:
        origin[direction] += H
    low, high = 0., H
    apothem = RADIUS*math.cos(math.pi/SIDES)
    for k in range(SIDES):
        angle = math.tau*(k+.5)/SIDES
        normal = (math.cos(angle), math.sin(angle))
        remaining = apothem - sum(a*b for a, b in zip(origin, normal))
        tangent = normal[1-direction]
        if tangent > 0:
            high = min(high, remaining/tangent)
        elif tangent < 0:
            low = max(low, remaining/tangent)
        elif remaining < 0:
            return 1.
    return 1.-max(0., high-low)/H


def check_budget(lines, probes, persistent, steps, threshold):
    def rows(label):
        return [line.split(',')[1:] for line in lines if line.startswith(label+',')]

    turn = steps//4
    dt = PERIOD/steps
    low, high = threshold-1.e-7, threshold+1.e-7
    solid, released = [polygon_mask(s)[0] for s in (low, high)]
    expected = set()
    for i, j in solid-released:
        for d in (0, 1):
            for sign in (-1, 1):
                x, y = (i-sign, j) if d == 0 else (i, j-sign)
                if (x, y) not in solid:
                    expected.update((x, y, k, d, sign) for k in range(NZ))
    require(len(expected) == 16, 'unexpected new face count')

    totals = []
    for row in rows('budget'):
        step, count = map(int, row[:2])
        a, b, c, measured, peak = map(float, row[2:])
        require(count == (16 if step == turn else 0), 'wrong pressure stencil')
        require(abs(a+b+c-measured) < 1.e-9 and 0 <= peak < 1.e-7, 'pressure split error')
        if step != turn:
            require(a == b == 0, 'operator change without a switch')
        totals.append(dict(persistent=persistent, steps=steps, step=step, opened=count,
                           opening=a, coupling=b, other=c, field=measured, pressure_max_error=peak))
    require(len(totals) == 3 and all(t['step'] == int(p[2]) and t['field'] == float(p[7])
                                    for t, p in zip(totals, probes)), 'wrong pressure comparison')

    closing = {}
    for row in rows('closed'):
        key = tuple(map(int, row[1:6]))
        require(int(row[0]) == turn+1 and key in expected and key not in closing, 'closing face')
        closing[key] = float(row[6])
    require(set(closing) == expected, 'incomplete closing probe')

    records = []
    height = high*math.cos(math.tau/steps)
    speed = -high*math.tau/PERIOD*math.sin(math.tau/steps)
    for row in rows('face'):
        key = tuple(map(int, row[1:6]))
        require(int(row[0]) == turn and key in expected, 'unexpected opening face')
        expected.remove(key)
        i, j, k, d, sign = key
        wall, predictor, accepted, delta_p = map(float, row[6:])
        require(abs(wall) < 1.e-16 and abs(predictor-dt*H*delta_p-accepted) < 1.e-15,
                'opening pressure gradient')
        require(abs(closing[key] - (sign*speed*H**2 if d == 1 else 0.)) < 1.e-16,
                'wrong wall speed after closing')
        before, at_turn, after = [aperture(i, j, d, sign, y) for y in (low, high, height)]
        # The lower face of each switching cell stays below the polygon.
        # Its outer vertical face is cut once, so its open length changes
        # by exactly the vertical displacement while the cut stays inside.
        if d == 1:
            require(before == at_turn == after == 1., 'lower face obstructed')
        else:
            require(0 < after < before < at_turn < 1
                    and abs((at_turn-before)*H - (high-low)) < 1.e-14
                    and abs((at_turn-after)*H - (high-height)) < 1.e-14,
                    'vertical intersection did not translate with cylinder')
        records.append(dict(persistent=persistent, steps=steps, i=i, j=j, k=k, axis=d, sign=sign,
                            area_low=H**2*before, area_high=H**2*at_turn, area_return=H**2*after,
                            low_wall=wall, high_predictor=predictor, high_accepted=accepted,
                            pressure_jump=delta_p, return_wall=closing[key]))
    require(not expected, 'missing opening face')
    return totals, records
