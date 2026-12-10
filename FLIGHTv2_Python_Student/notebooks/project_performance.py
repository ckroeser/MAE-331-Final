"""MAE 331 Unit 2 performance equations with the FLIGHTv2 project data.

The course polar generator supplies moment balance. This adapter builds supported
rising-lift curves from each aircraft's own model at the actual altitude.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flightv2 import Config, aero_model, atmos, eom, level_flight_config, load_aircraft, load_model, run
from flightv2.aero import _thrust
from flightv2.equations_of_motion import SimState
from flightv2.jsbsim_data import imported_thrust
from perf331 import G0, breguet_jet, turn_radius, turn_rate


@dataclass(frozen=True)
class SpeedBand:
    low: float
    high: float
    lower_limit: str
    upper_limit: str


@dataclass(frozen=True)
class SpeedSweep:
    speed: np.ndarray
    drag: np.ndarray
    thrust: np.ndarray
    excess_power: np.ndarray  # Specific excess power [m/s]
    bands: tuple[SpeedBand, ...]

    def climb_peak(self):
        """Return sampled maximum (TAS, rate) or (nan, nan) if unsupported."""
        if not np.isfinite(self.excess_power).any():
            return np.nan, np.nan
        i = np.nanargmax(self.excess_power)
        return self.speed[i], self.excess_power[i]


@dataclass(frozen=True)
class ManeuverSweep:
    tas: np.ndarray
    eas: np.ndarray
    instantaneous: np.ndarray
    sustained: np.ndarray
    corner_tas: float | None

    def best_sustained(self):
        """Return (TAS, n, deg/s, radius) for the fastest positive-load turn."""
        turning = self.sustained > 1.0 + 1e-8
        if not turning.any():
            return np.nan, np.nan, np.nan, np.nan
        speed, load = self.tas[turning], self.sustained[turning]
        rate = turn_rate(speed, load)
        i = np.argmax(rate)
        return speed[i], load[i], np.rad2deg(rate[i]), turn_radius(speed[i], load[i])


def cruise_range_m(speed, lift_drag, fuel_scale=1.0, *, propeller=False, burn=0.15,
                   jet_tsfc_per_hour=0.90, prop_bsfc_kg_per_kwh=0.30, efficiency=0.80):
    """Unit 2 Breguet scenarios at fixed V, L/D, fuel consumption and eta."""
    if fuel_scale <= 0 or not 0 < burn < 1:
        raise ValueError("Use positive fuel consumption and a burn fraction between 0 and 1.")
    if propeller:
        # Unit 2's weight-based BSFC is g times the mass-based SI value.
        weight_bsfc = G0*prop_bsfc_kg_per_kwh*fuel_scale/3.6e6
        return efficiency/weight_bsfc*lift_drag*np.log(1/(1-burn))
    c_t = jet_tsfc_per_hour*fuel_scale/3600
    return breguet_jet(None, 1.0, 1.0-burn, speed, lift_drag, cT=c_t)[0]


class ProjectAircraft:
    """One packaged aircraft with a cache of direct-model polar slices."""

    def __init__(self, name, path, trimmed_point, *, mach_points=11, alpha_points=17):
        """Load a project JSON, or the built-in MB-339 when path is None."""
        self.name = name
        if path is None:
            if name != "MB339":
                raise ValueError("Only the demonstration MB339 uses a built-in model.")
            self.model = load_model(name)
            self.configuration = {"loading": "Packaged nominal clean mass and reference CG"}
            # Use the same subsonic window as the demonstration's T-38.
            self.limits = {"mach": [.20, .80], "altitude_m": [500., 10000.],
                           "alpha_rad": [-.08, .22]}
        else:
            self.model = load_aircraft(Path(path))
            self.configuration = self.model.geometry["configuration"]
            self.limits = self.model.geometry["imported_aero"].data["limits"]
        self.weight = self.model.mSim*G0
        self.area = self.model.S
        self.mach_grid = np.linspace(*self.limits["mach"], mach_points)
        a_low, a_high = self.limits["alpha_rad"]
        # Use the low-angle scan common to the course polar exports.
        self.alpha_grid = np.linspace(max(a_low, -.08), min(a_high, .22), alpha_points)
        self.trimmed_point = trimmed_point
        self._polars = {}

    def trim_state(self, altitude, speed, *, linearize=False):
        """Return nominal state and controls, plus the requested linearization."""
        options = dict(LINEAR=int(linearize), SIMUL=0, jacobian_method="central")
        if self.model.MODEL == "Imported":
            cfg = level_flight_config(self.model, altitude, speed, **options)
            result = run(cfg, model=self.model, verbose=False) if linearize else None
            alpha, theta, bank = np.deg2rad([cfg.alpha, cfg.theta, cfg.phi])
            aileron, rudder, pitch = np.deg2rad([cfg.dA, cfg.dR, cfg.dS])
            throttle = cfg.dT
        else:
            cfg = Config(ACtype=self.model.ACtype, ALTITUDE=altitude, Vunit="TASm", VELOCITY=speed,
                         delu=np.zeros(7), **options)
            result = run(cfg, model=self.model, verbose=False)
            if result.ExitFlag != 1:
                raise ValueError(f"{self.name}: level trim did not converge.")
            pitch, throttle, theta = result.OptParam
            alpha, bank, aileron, rudder = theta, 0., 0., 0.
        x, u = np.zeros(12), np.zeros(7)
        x[[0, 2, 5, 9, 10]] = [speed*np.cos(alpha), speed*np.sin(alpha), -altitude, bank, theta]
        u[[1, 2, 3, 6]] = [aileron, rudder, throttle, pitch]
        return x, u, result if linearize else None

    def trim_check(self, altitude, speed):
        """Check the six accelerations and evaluate drag at nominal level trim."""
        x, u, _ = self.trim_state(altitude, speed)
        alpha = np.arctan2(x[2], x[0])
        state = SimState(self.model, u, x, speed, np.array([0., 1.]), np.zeros((2, 7)), CONHIS=0)
        accel = eom(0., x, state)[[0, 1, 2, 6, 7, 8]]
        coeff = aero_model(x, u, alpha, 0., speed, self.model)
        density = atmos(altitude).airDens
        drag = .5*density*speed**2*self.area*coeff.CD
        return dict(alpha_deg=np.rad2deg(alpha), pitch_deg=np.rad2deg(u[6]), aileron_deg=np.rad2deg(u[1]),
                    rudder_deg=np.rad2deg(u[2]), bank_deg=np.rad2deg(x[9]), throttle=u[3],
                    force_residual=max(abs(accel[:3])), moment_residual=max(abs(accel[3:])),
                    density_kg_m3=density, area_m2=self.area, CD=coeff.CD,
                    drag_N=drag, power_W=drag*speed, lift_drag=coeff.CL/coeff.CD)

    def _altitude_polars(self, altitude):
        if altitude in self._polars:
            return self._polars[altitude]
        h_low, h_high = self.limits["altitude_m"]
        if not h_low <= altitude <= h_high:
            raise ValueError(f"{self.name}: altitude {altitude:g} m outside the model limits.")
        curves = []
        for i, mach in enumerate(self.mach_grid):
            # The model recomputes Mach from TAS. Keep endpoint roundoff inside its guard.
            evaluated_mach = mach
            if i == 0:
                evaluated_mach += 1e-10
            elif i == len(self.mach_grid)-1:
                evaluated_mach -= 1e-10
            points = []
            for alpha in self.alpha_grid:
                point = self.trimmed_point(self.model, alpha, evaluated_mach, altitude)
                if point is None or point[8] <= 0:
                    if points:
                        break  # Never bridge a gap in the trim data.
                    continue
                cl, cd = point[7:9]
                if points and cl <= points[-1][0] + 1e-6:
                    break  # Stop on the initial rising-lift branch.
                points.append((cl, cd))
            curves.append(np.array(points).T if len(points) >= 2 else None)
        self._polars[altitude] = curves
        return curves

    def lift_drag_curve(self, altitude, speed):
        """Return (CL, CD) knots at this Mach or None outside supported coverage."""
        mach = speed/atmos(altitude).soundSpeed
        grid = self.mach_grid
        if mach < grid[0]-1e-10 or mach > grid[-1]+1e-10:
            return None
        curves = self._altitude_polars(altitude)
        right = min(int(np.searchsorted(grid, mach)), len(grid)-1)
        left = max(right-1, 0)
        for idx in (left, right):
            if abs(grid[idx]-mach) < 1e-10:
                return curves[idx]
        c0, c1 = curves[left], curves[right]
        if c0 is None or c1 is None:
            return None
        # Linear interpolation at common CL, restricted to the overlap.
        lo, hi = max(c0[0, 0], c1[0, 0]), min(c0[0, -1], c1[0, -1])
        if hi <= lo:
            return None
        knots = np.unique(np.r_[lo, c0[0], c1[0], hi])
        cl = knots[(knots >= lo) & (knots <= hi)]
        frac = (mach-grid[left])/(grid[right]-grid[left])
        cd = (1-frac)*np.interp(cl, *c0) + frac*np.interp(cl, *c1)
        return np.array([cl, cd])

    def available_thrust(self, altitude, speed, *, thrust_scale=1., power_anchor=None):
        """Packaged full throttle or a power proxy matching thrust at anchor TAS."""
        v = speed if power_anchor is None else power_anchor
        if self.model.MODEL == "Imported":
            thrust = imported_thrust(self.model, 1., altitude, v)
        else:
            thrust = _thrust(1., -altitude, atmos(altitude).airDens, self.model.StaticThrust)
        if power_anchor is not None:
            thrust *= power_anchor/speed
        return thrust_scale*np.broadcast_to(thrust, np.shape(speed))

    def drag(self, altitude, speed, load=1., *, lift_cap):
        """Unit 2: L=nW, CL=L/(qS), D=qS*CD. Unsupported cases return NaN."""
        if speed <= 0 or load <= 0:
            raise ValueError("TAS and positive load factor must exceed zero.")
        curve = self.lift_drag_curve(altitude, speed)
        q_area = .5*atmos(altitude).airDens*speed**2*self.area
        cl = load*self.weight/q_area
        if curve is None or cl < curve[0, 0]-1e-10 or cl > min(curve[0, -1], lift_cap)+1e-10:
            return np.nan
        return q_area*np.interp(cl, *curve)

    def _speed_grid(self, altitude, lift_cap, samples, extra=()):
        atmosphere = atmos(altitude)
        lo, hi = self.mach_grid[[0, -1]]*atmosphere.soundSpeed
        lift_speed = np.sqrt(2*self.weight/(atmosphere.airDens*self.area*lift_cap))
        speeds = np.unique(np.r_[np.linspace(lo, hi, samples), lift_speed, extra])
        return speeds[(speeds >= lo) & (speeds <= hi)], lift_speed

    def level_sweep(self, altitude, lift_cap, *, thrust_scale=1., power_anchor=None, samples=121):
        speed, lift_speed = self._speed_grid(altitude, lift_cap, samples)
        drag = np.array([self.drag(altitude, v, lift_cap=lift_cap) for v in speed])
        thrust = self.available_thrust(altitude, speed, thrust_scale=thrust_scale,
                                       power_anchor=power_anchor)
        margin = thrust-drag
        feasible = np.isfinite(margin) & (margin >= 0)
        starts = np.flatnonzero(feasible & ~np.r_[False, feasible[:-1]])
        stops = np.flatnonzero(feasible & ~np.r_[feasible[1:], False])

        def edge(i, neighbor, domain_label):
            if neighbor < 0 or neighbor >= len(speed):
                return speed[i], domain_label
            if np.isfinite(margin[neighbor]):
                a, b = sorted((i, neighbor))
                cross = speed[a]-margin[a]*(speed[b]-speed[a])/(margin[b]-margin[a])
                return cross, "thrust crossing"
            label = "lift cap" if abs(speed[i]-lift_speed) < 1e-7 else "lift/trim coverage"
            return speed[i], label

        bands = []
        for i, j in zip(starts, stops):
            lo, low_reason = edge(i, i-1, "model Mach floor")
            hi, high_reason = edge(j, j+1, "model Mach cap")
            bands.append(SpeedBand(lo, hi, low_reason, high_reason))
        return SpeedSweep(speed, drag, thrust, speed*margin/self.weight, tuple(bands))

    def maneuver_sweep(self, altitude, lift_cap, load_cap, *, thrust_scale=1.,
                       power_anchor=None, samples=121):
        # As in Unit 2, n_inst is the minimum of lift and structural limits.
        # For sustained n, intersect the full drag curve with available thrust.
        rho = atmos(altitude).airDens
        corner = np.sqrt(2*self.weight*load_cap/(rho*self.area*lift_cap))
        tas, _ = self._speed_grid(altitude, lift_cap, samples, extra=(corner,))
        inst, sustained = np.full_like(tas, np.nan), np.full_like(tas, np.nan)
        for i, speed in enumerate(tas):
            curve = self.lift_drag_curve(altitude, speed)
            if curve is None:
                continue
            cl_row, cd_row = curve
            q_area = .5*rho*speed**2*self.area
            cl_level = self.weight/q_area
            cl_top = min(lift_cap, cl_row[-1], load_cap*cl_level)
            if cl_level > cl_top+1e-10 or cl_level < cl_row[0]-1e-10:
                continue
            cl_top = max(cl_top, cl_level)
            inst[i] = cl_top/cl_level
            cl = np.r_[cl_level, cl_row[(cl_row > cl_level) & (cl_row < cl_top)], cl_top]
            required = q_area*np.interp(cl, cl_row, cd_row)
            available = self.available_thrust(altitude, speed, thrust_scale=thrust_scale,
                                              power_anchor=power_anchor)
            margins = available-required
            if margins[0] < 0:
                continue
            j = np.flatnonzero(margins >= 0)[-1]
            n_cl = cl[j]
            if j < len(cl)-1:
                n_cl -= margins[j]*(cl[j+1]-cl[j])/(margins[j+1]-margins[j])
            sustained[i] = n_cl/cl_level
        eas = tas*np.sqrt(rho/atmos(0.).airDens)
        curve = self.lift_drag_curve(altitude, corner)
        corner_supported = curve is not None and curve[0, 0] <= lift_cap <= curve[0, -1]
        return ManeuverSweep(tas, eas, inst, sustained, corner if corner_supported else None)
