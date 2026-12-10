# Exercises

Each file here has a working simulation wrapped around one piece of physics
that has been taken out. You write the missing formulas; everything else —
trim, integration, the linear model, the plots — already works. When your
version is right, the program flies it.

Run one from the top of the project:

```bash
python exercises/ex4_equations_of_motion.py
```

| | Exercise | You write |
| --- | --- | --- |
| 1 | `ex1_rotation_matrix.py` | The Earth-to-body direction-cosine matrix from the Euler angles |
| 2 | `ex2_atmosphere.py` | The standard-atmosphere lookup: linear in geopotential altitude, exponential in geometric |
| 3 | `ex3_aerodynamic_model.py` | The coefficient build-up: table value plus rate and control terms |
| 4 | `ex4_equations_of_motion.py` | The twelve equations of motion — the centrepiece |
| 5 | `ex5_trim.py` | The quadratic cost whose minimum is the trim condition |

They are independent: exercise 4 does not need your answer to exercise 1. Do
them in any order. Exercise 4 is the one to do if you only do one.

## What you get back

Each script does three things.

**A self-test on properties**, before any numbers are compared. A rotation
matrix has to be orthonormal with determinant +1; a trim cost has to be
non-negative and lowest at the solution; angle of attack has to raise lift.
These catch the errors that make the detailed comparison unreadable.

**A graded comparison against the reference**, at several flight conditions
chosen to switch on one group of terms at a time. For the equations of motion
they run from straight and level — where only the forces and gravity matter —
up to a general manoeuvre. So a report like this

```
eom: FAIL
  ok   straight and level (forces, gravity, thrust only)
  FAIL rolling, pitching, yawing (rate coupling terms)
       xdot[6]  dp/dt, roll acceleration, rad/s^2: got 0.234636, expected -0.234636
```

is telling you your forces and gravity are right and your rotational coupling
is not — and the sign flip says exactly which term.

**Your own aircraft, flown.** Pass all the cases and the script trims,
linearises and integrates *your* code, then prints the modes and draws the
figures:

```
JetTrainM  |  3050 m (10007 ft)  |  Mach 0.300  |  TAS 98.5 m/s  |  qbar 4382 N/m^2
TRIM    alpha   5.93 deg   stabilator  -5.63 deg   throttle  12.1 %   cost 1.8e-11
MODES
  Short period     wn  3.4316 rad/s   zeta +0.2936   T     1.83 s
  Dutch roll       wn  3.3391 rad/s   zeta +0.1748   T     1.88 s
  Phugoid          wn  0.1393 rad/s   zeta +0.0502   T    45.11 s
  Roll subsidence  tau     0.85 s
  Spiral           tau     6.41 s
```

## Working on one piece at a time

You do not have to run the whole script. Anything you can replace, you can also
test on its own:

```python
from flightv2.teaching import check, fly, reference_state

st, x, u = reference_state()      # a trimmed aircraft to try things on
print(my_eom(0.0, x, st))         # what does your function give?

check(eom=my_eom)                 # grade it
fly(eom=my_eom)                   # fly it
```

`check` takes one replacement at a time. `fly` takes as many as you like, so
once you have written several you can fly all of them together:

```python
fly(dcm=my_dcm, atmos=my_atmos, eom=my_eom)
```

## Things that will trip you up

**Radians and degrees.** Every angle inside the equations is in radians. The
tables are the exception: the alpha-dependent tables are indexed in degrees,
because that is how aerodynamic data is published.

**Which way the rotation matrix goes.** `dcm` takes a vector in *Earth* axes
and returns it in *body* axes. To go the other way — body velocity to Earth
position rate — you need its transpose. Many references tabulate the transpose
of what is wanted here.

**z is positive down.** Altitude is `-x[5]`. A climb is a negative `dz/dt`.

**Chord for pitch, span for roll and yaw.** Longitudinal rate derivatives are
made dimensionless with `cBar/(2V)`, lateral-directional ones with `b/(2V)`.

**Flying off the end of a table.** Each aircraft is only tabulated over a
range of Mach or angle of attack. Outside it there is no data, and the
simulation would fill your results with NaN. `fly` turns that into a message
saying which quantity left which range; that is usually a sign the trim
condition is outside the model's envelope, not that your formulas are wrong.
