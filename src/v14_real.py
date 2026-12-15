"""v14: real landscapes from the Cell2Fire example instances (Canadian FBP fuel grids and elevation, 100-m cells).

Windows of g x g cells (2 x 2 km for g=20, 3 x 3 km for g=30) are taken from six landscapes in Alberta and British
Columbia (Dogrib, Arrowhead, Revelstoke, Glacier National Park, Central Kootenay, Mica Creek). In each window
  fuel     FBP fuel type -> ordinal flammability index in [0.25, 1] (our mapping, see FUEL_INDEX); non-fuel cells
           (water, rock, non-vegetated) cannot burn: spread into and from them has probability 0;
  terrain  elevation rescaled to [0, 1] within the window (drives the uphill term and, as in the original model, the
           engine access threshold 0.80);
  exposure the original synthetic pattern (background 0.92 plus the three hotspots); non-fuel cells have value 0;
  wind     direction from the first hour of the instance weather file (the 2001 Dogrib fire weather); severity and
           wind speed from the severity profile.
Ignition cells of the scenario that fall on non-fuel cells are moved to the nearest fuel cell. All random numbers of
the scenario are unchanged. 'rweather' replays the hourly wind speed and direction of the weather file during the
episode (held at the last hour afterwards), while the decision model keeps the first hour as its forecast."""
import math, os, re
import numpy as np
DATA = os.environ.get("C2F_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data", "cell2fire"))
LANDS = ["dogrib", "Arrowhead", "Revelstoke", "GlacierNationalPark", "CentralKootenay", "MicaCreek"]


def fuel_index_alt(ft, fuelmap):
    """Alternative mappings for the sensitivity analysis: 'uniform' gives every burnable type the same index 0.625;
    'twoclass' gives conifer, grass, slash and dead-fir types 0.90 and deciduous and boreal mixedwood types 0.35."""
    base = fuel_index(ft)
    if base <= 0 or fuelmap == "ordinal":
        return base
    if fuelmap == "uniform":
        return 0.625
    if fuelmap == "twoclass":
        ft = ft.strip()
        return 0.35 if (ft.startswith("D-") or ft.startswith("M-1") or ft.startswith("M-2")) else 0.90
    raise ValueError(fuelmap)


def fuel_index(ft):
    ft = ft.strip()
    base = {"C-1": .60, "C-2": .90, "C-3": .80, "C-4": .95, "C-5": .40, "C-6": .75, "C-7": .55, "D-1": .30, "D-2": .25,
            "D-1/D-2": .28, "S-1": .70, "S-2": .65, "S-3": .60, "O-1a": .85, "O-1b": .90, "M-3": .85, "M-4": .80, "M-3/M-4": .82}
    if ft in base:
        return base[ft]
    m = re.match(r"M-[12](?:/M-2)?\s*\((\d+)\s*PC\)", ft)
    if m:
        return .30 + .60 * int(m.group(1)) / 100.0
    if ft.startswith("M-1") or ft.startswith("M-2"):
        return .55
    return 0.0          # non-fuel and unknown


def _asc(path):
    with open(path) as f:
        hdr = {}
        for _ in range(6):
            k, v = f.readline().split()[:2]; hdr[k.lower()] = float(v)
        a = np.loadtxt(f)
    return a, hdr


_CACHE = {}


def landscape(name):
    if name in _CACHE:
        return _CACHE[name]
    d = os.path.join(DATA, name)
    forest, _ = _asc(os.path.join(d, "Forest.asc")); elev, _ = _asc(os.path.join(d, "elevation.asc"))
    types = {}
    with open(os.path.join(d, "fbp_lookup_table.csv")) as f:
        next(f)
        for line in f:
            p = line.split(",")
            if len(p) >= 4:
                types[int(float(p[0]))] = p[3].strip()
    fuel = np.vectorize(lambda c: fuel_index(types.get(int(c), "")))(forest)
    import csv
    W = list(csv.DictReader(open(os.path.join(d, "Weather.csv"))))
    ws = np.array([float(r["WS"]) for r in W]); wd = np.array([float(r["WD"]) for r in W])
    _CACHE[name] = dict(fuel=fuel, elev=elev, ws=ws, wd=wd, codes=forest, types=types)
    return _CACHE[name]


def wind_angle(wd_deg):
    """Meteorological direction (wind from, degrees clockwise from north) -> direction the fire is pushed, in the
    simulator's (row, col) frame with rows increasing southward: (dy, dx) = (-cos b, sin b), b = wd + 180."""
    b = math.radians(wd_deg + 180.0)
    return math.atan2(-math.cos(b), math.sin(b))


def windows(g, per_land=4, min_fuel=0.85):
    key = ("win", g, per_land)
    if key in _CACHE:
        return _CACHE[key]
    out = []
    for li, name in enumerate(LANDS):
        L = landscape(name); ny, nx = L["fuel"].shape
        rng = np.random.default_rng([4141, li, g]); got = 0; tries = 0
        while got < per_land and tries < 20000:
            tries += 1
            y0 = int(rng.integers(0, ny - g)); x0 = int(rng.integers(0, nx - g))
            f = L["fuel"][y0:y0 + g, x0:x0 + g]; e = L["elev"][y0:y0 + g, x0:x0 + g]
            if (e <= -9000).any() or (f > 0).mean() < min_fuel or e.max() - e.min() < 1:
                continue
            if any(o[0] == name and abs(o[1] - y0) < g and abs(o[2] - x0) < g for o in out):
                continue
            out.append((name, y0, x0)); got += 1
    _CACHE[key] = out
    return out


def spread_risk_nf(W, fuel, h, value, sev, ws, wa):
    g = fuel.shape[0]; sp = np.zeros((g, g, 8))
    for y in range(g):
        for x in range(g):
            if fuel[y, x] <= 0:
                continue
            for k, (dy, dx) in enumerate(W.DIRS):
                ny, nx = y + int(dy), x + int(dx)
                if 0 <= ny < g and 0 <= nx < g and fuel[ny, nx] > 0:
                    align = max(0.0, math.cos(math.atan2(int(dy), int(dx)) - wa))
                    p = .02 + .12 * fuel[y, x] + .09 * fuel[ny, nx] + .10 * ws * align + .04 * max(0.0, h[ny, nx] - h[y, x])
                    sp[y, x, k] = min(.74, max(.01, p * sev))
    risk = value.copy()
    for y in range(g):
        for x in range(g):
            for k, (dy, dx) in enumerate(W.DIRS):
                ny, nx = y + int(dy), x + int(dx)
                if 0 <= ny < g and 0 <= nx < g:
                    risk[y, x] += sp[y, x, k] * value[ny, nx]
    return sp, risk


def real_landscape(W, sc, fuelmap="ordinal"):
    g = sc['active'].shape[0]; wins = windows(g)
    name, y0, x0 = wins[sc['run_id'] % len(wins)]; L = landscape(name)
    fuel = L["fuel"][y0:y0 + g, x0:x0 + g].copy(); e = L["elev"][y0:y0 + g, x0:x0 + g]
    if fuelmap != "ordinal":
        codes = L["codes"][y0:y0 + g, x0:x0 + g]
        fuel = np.vectorize(lambda c: fuel_index_alt(L["types"].get(int(c), ""), fuelmap))(codes)
    h = (e - e.min()) / (e.max() - e.min())
    yy, xx = np.mgrid[0:g, 0:g]; scale = (g - 1) / 14.0; shift = (sc['run_id'] % 3) - 1; sigma = max(0.75, 2.2 * scale)
    value = np.full((g, g), 0.925)
    for cy, cx, amp in [(4.0 * scale, (11.0 + shift) * scale, 1.55), ((11.0 - shift) * scale, 4.0 * scale, 1.40), (7.0 * scale, 7.0 * scale, 1.05)]:
        value += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    value[fuel <= 0] = 0.0
    wa = wind_angle(L["wd"][0])
    sp, risk = spread_risk_nf(W, fuel, h, value, sc['sev'], sc['ws'], wa)
    active = np.zeros_like(sc['active']); fy, fx = np.nonzero(fuel > 0)
    for y, x in zip(*np.nonzero(sc['active'])):
        if fuel[y, x] <= 0:
            k = int(np.argmin((fy - y) ** 2 + (fx - x) ** 2)); y, x = fy[k], fx[k]
        active[y, x] = 1
    out = dict(sc); out.update(fuel=fuel, slope=h, value=value, sp=sp, risk=risk, wa=wa, active=active, burned=active.copy(),
                               real_window=f"{name}:{y0}:{x0}")
    return out


def real_weather_sp(W, sc, T):
    name = sc['real_window'].split(":")[0]; L = landscape(name); out = []
    for t in range(T):
        k = min(t, len(L["ws"]) - 1)
        sp, _ = spread_risk_nf(W, sc['fuel'], sc['slope'], sc['value'], sc['sev'], sc['ws'] * L["ws"][k] / L["ws"][0], wind_angle(L["wd"][k]))
        out.append(sp)
    return out
