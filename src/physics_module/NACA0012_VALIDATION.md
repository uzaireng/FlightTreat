# NACA 0012 aerodynamic accuracy validation

This report compares the 2D viscous-inviscid panel solver with published NACA 0012 data. The reference files were not edited for the comparison.

Error is FlightTreat minus the reference. Relative error is that difference divided by the absolute reference value. Relative error is left blank when the reference is within 0.05 of zero for lift, 0.20 for pressure, or 0.002 for drag, because a tiny denominator is not a useful percentage.

## Reference sources and operating conditions

The tables live in `datasets/modules/physics/naca0012_reference/`. They were copied from the NASA Turbulence Modeling Resource NACA 0012 validation page on 6 November 2026.

| Quantity | Source | Conditions used | Why this source |
|---|---|---|---|
| Lift coefficient, CL | Ladson, NASA TM 4074 (1988), file `CLCD_Ladson_expdata.dat` | Re = 6×10⁶, M = 0.15, 120-grit trip. FlightTreat is run at those Re and M with Prandtl–Glauert on. | A force table, not a digitised plot. NASA uses it for forces at this Reynolds number. Lift is taken from it. Drag is not, because the grit trip is not this solver's boundary layer. |
| Lift-curve slope | McCroskey, AGARD CP-429 / NASA TM 100019 (1987), file `0012.mccroskeydata.cl.dat` | The file's fit at Re = 6×10⁶, M = 0.15 | A published fit across several tunnels. It is a slope check, not a second polar. |
| Pressure coefficient, Cp | Gregory and O'Reilly, R&M 3726 (1970), file `CP_Gregory_expdata.dat` | Re = 2.88×10⁶, M = 0.15, upper surface, α = 0°, 10°, 15°. The file does not record Mach. M = 0.15 is inside the 0.08–0.16 range McCroskey lists for this test. | NASA recommends this distribution over the Ladson, Hill, and Johnson pressures because the leading-edge peak is better resolved. |
| Drag coefficient, CD | Abbott and von Doenhoff, *Theory of Wing Sections* (1959), file `0012.abbottdata.cd.dat` | Re = 6×10⁶, natural transition. Compared at the lift FlightTreat actually produced. | Same section, same Reynolds number, and natural transition, which is the class this solver runs. |

Ladson drag is not a validation target. That test fixed transition with grit. This solver transitions on its own with Michel's criterion and cannot place a trip. The two drag conditions do not match, so a Ladson CD error is not reported as an accuracy result.

Ladson, Hill, and Johnson Cp (NASA TM 100526) is also not used. It was measured at Mach 0.3 on a model of aspect ratio 1.333, and the NASA page says the leading-edge suction peak is poorly resolved.

## Solver setup

NACA 0012, chord 1, closed trailing edge (the generator's thickness coefficient is 0.1036 so the trailing edge meets). Maximum thickness on this mesh is 0.1200 chords. 120 cosine-clustered panels, leading-edge and trailing-edge cluster factors 1, which is the workbench default. Regime `viscous_inviscid`. Freestream speed 1 and density 1.225. The 8×8 Cartesian farfield is built because the solver requires it; surface Cp and the forces do not read that grid.

The wind-tunnel models are the ordinary blunt-trailing-edge NACA 0012. NASA's own CFD grids use a slightly thinned sharp-trailing-edge scaling. That geometry difference is small next to the lift differences below and is not offered as the cause of them.

## Lift

120-grit Ladson stations. The grit span is the lowest and highest CL among the 80, 120, and 180 grit rows within 0.2° of that angle. Alpha = 0 has no Ladson row; the nearby tripped measurement at 0.01° is CL = -0.0122.

| α (deg) | CL reference | CL FlightTreat | Absolute error | Relative error | Grit span | Converged | Separated |
|---:|---:|---:|---:|---:|---|---|---|
| -4.01 | -0.4466 | -0.4421 | 0.0045 | 1.0% | -0.4466 to -0.4363 | yes | no |
| -2.12 | -0.2425 | -0.2356 | 0.0069 | 2.8% | -0.2425 to -0.2213 | yes | no |
| 0.00 | — | -0.0009 | — | — | -0.0126 to -0.0115 | yes | no |
| 0.01 | -0.0122 | 0.0003 | 0.0125 | — | -0.0126 to -0.0013 | yes | no |
| 2.15 | 0.2236 | 0.2373 | 0.0137 | 6.1% | 0.2125 to 0.2236 | yes | no |
| 4.11 | 0.4397 | 0.4527 | 0.0130 | 3.0% | 0.4316 to 0.4397 | yes | no |
| 6.01 | 0.6487 | 0.6674 | 0.0187 | 2.9% | 0.6487 to 0.6558 | yes | no |
| 8.08 | 0.8701 | 0.9212 | 0.0511 | 5.9% | 0.8689 to 0.8701 | yes | no |
| 10.10 | 1.0775 | 1.1512 | 0.0737 | 6.8% | 1.0707 to 1.0809 | yes | no |
| 12.13 | 1.2720 | 1.3823 | 0.1103 | 8.7% | 1.2605 to 1.2720 | yes | no |
| 15.27 | 1.5280 | 1.7480 | 0.2200 | 14.4% | 1.5129 to 1.5280 | no | no |
| 18.18 | 1.1886 | 2.0882 | 0.8996 | 75.7% | 0.9967 to 1.1886 | no | yes |

From 0.01° to 6.01° the FlightTreat lift slope is **0.1112 per degree**. The McCroskey fit at this Reynolds number and Mach number is **0.1075 per degree**. Absolute slope error 0.0037 per degree, relative error 3.4%.

The same 4.11° case shows where the extra lift comes from.

| Case at 4.11° | CL |
|---|---:|
| Ladson 120-grit | 0.4397 |
| Viscous-inviscid, M = 0.15 | 0.4527 |
| Viscous-inviscid, M = 0 | 0.4493 |
| Inviscid, M = 0.15 | 0.4980 |

At 4.11° the viscous-inviscid CL at M = 0.15 is 0.4527. Turning Mach off leaves CL at 0.4493. The inviscid solution at M = 0.15 is 0.4980. Viscous coupling changes CL by -0.0452 from that inviscid solution. Prandtl–Glauert changes the viscous CL by +0.0034.

Through 6° the run is converged and the boundary layer stays attached. CL is high by 0.0137 at 2.15° (6.1% of the measured lift) and by 0.0187 at 6.01° (2.9%). The grit-to-grit CL span on those attached stations is at most 0.0111, so the miss is larger than the trip scatter. The relative errors at -4.01° and -2.12° are 1.0% and 2.8%. From 8° the lower surface meets Thwaites separation ahead of Michel transition. The march treats that as a lower-surface laminar separation that reattaches (onset s=0.933, reattachment s=0.959). By 18° the experiment has stalled (CL 1.1886) while the panel solution is still at 2.0882.

## Pressure

Upper-surface Cp from Gregory and O'Reilly. FlightTreat Cp is interpolated in x/c onto each experimental station that lies inside the panel x-range. Stations outside that range are dropped rather than extrapolated. The file says the points were digitised from a photocopy and are only approximate. A mid-chord band, 0.05 ≤ x/c ≤ 0.90, is summarised beside the full set so one leading-edge point does not hide the rest.

### α = 0°

Re = 2.88e+06, M = 0.15. CL = 0.0004, CD = 0.00621. Converged: yes. Separated: no. Stations compared: 23. Dropped: 2.

| | Mean absolute error | Maximum absolute error |
|---|---:|---:|
| All compared stations | 0.032 | 0.207 |
| 0.05 ≤ x/c ≤ 0.90 | 0.011 | 0.030 |

| x/c | Cp reference | Cp FlightTreat | Absolute error | Relative error |
|---:|---:|---:|---:|---:|
| 0.0023 | 0.848 | 0.657 | -0.191 | -22.5% |
| 0.0050 | 0.456 | 0.405 | -0.051 | -11.2% |
| 0.0053 | 0.174 | 0.381 | 0.207 | — |
| 0.0142 | -0.044 | -0.027 | 0.018 | — |
| 0.0209 | -0.175 | -0.160 | 0.016 | — |
| 0.0474 | -0.373 | -0.347 | 0.026 | 6.9% |
| 0.0779 | -0.396 | -0.404 | -0.007 | -1.8% |
| 0.0976 | -0.419 | -0.414 | 0.005 | 1.3% |
| 0.1282 | -0.419 | -0.416 | 0.003 | 0.7% |
| 0.1500 | -0.411 | -0.412 | -0.001 | -0.3% |
| 0.1784 | -0.403 | -0.403 | -0.001 | -0.1% |
| 0.2897 | -0.367 | -0.350 | 0.017 | 4.6% |
| 0.3224 | -0.347 | -0.335 | 0.012 | 3.4% |
| 0.3879 | -0.308 | -0.278 | 0.030 | 9.6% |
| 0.4490 | -0.268 | -0.252 | 0.016 | 6.0% |
| 0.5144 | -0.229 | -0.210 | 0.020 | 8.6% |
| 0.5799 | -0.190 | -0.175 | 0.015 | — |
| 0.6388 | -0.159 | -0.142 | 0.017 | — |
| 0.7043 | -0.115 | -0.103 | 0.011 | — |
| 0.7676 | -0.065 | -0.063 | 0.002 | — |
| 0.8352 | -0.026 | -0.013 | 0.013 | — |
| 0.8963 | 0.035 | 0.047 | 0.012 | — |
| 0.9595 | 0.098 | 0.150 | 0.052 | — |

### α = 10°

Re = 2.88e+06, M = 0.15. CL = 1.1390, CD = 0.01274. Converged: yes. Separated: no. Stations compared: 22. Dropped: 2.

| | Mean absolute error | Maximum absolute error |
|---|---:|---:|
| All compared stations | 0.077 | 0.568 |
| 0.05 ≤ x/c ≤ 0.90 | 0.045 | 0.095 |

| x/c | Cp reference | Cp FlightTreat | Absolute error | Relative error |
|---:|---:|---:|---:|---:|
| 0.0022 | -5.044 | -5.612 | -0.568 | -11.3% |
| 0.0087 | -5.241 | -5.090 | 0.151 | 2.9% |
| 0.0131 | -4.671 | -4.659 | 0.013 | 0.3% |
| 0.0175 | -4.321 | -4.279 | 0.042 | 1.0% |
| 0.0480 | -2.743 | -2.888 | -0.144 | -5.3% |
| 0.0742 | -2.261 | -2.356 | -0.095 | -4.2% |
| 0.0983 | -1.954 | -2.047 | -0.093 | -4.7% |
| 0.1245 | -1.734 | -1.812 | -0.078 | -4.5% |
| 0.1463 | -1.559 | -1.639 | -0.080 | -5.1% |
| 0.1769 | -1.361 | -1.454 | -0.092 | -6.8% |
| 0.2882 | -1.008 | -1.049 | -0.040 | -4.0% |
| 0.3210 | -0.942 | -0.959 | -0.017 | -1.8% |
| 0.3843 | -0.787 | -0.809 | -0.021 | -2.7% |
| 0.4476 | -0.654 | -0.686 | -0.032 | -4.9% |
| 0.5153 | -0.543 | -0.558 | -0.014 | -2.6% |
| 0.5764 | -0.433 | -0.466 | -0.034 | -7.8% |
| 0.6376 | -0.344 | -0.379 | -0.035 | -10.2% |
| 0.7009 | -0.255 | -0.292 | -0.037 | -14.5% |
| 0.7664 | -0.166 | -0.202 | -0.036 | — |
| 0.8319 | -0.099 | -0.107 | -0.008 | — |
| 0.8930 | -0.010 | -0.003 | 0.006 | — |
| 0.9585 | 0.079 | 0.135 | 0.056 | — |

### α = 15°

Re = 2.88e+06, M = 0.15. CL = 1.7210, CD = 0.02134. Converged: no. Separated: yes. Stations compared: 22. Dropped: 2.

| | Mean absolute error | Maximum absolute error |
|---|---:|---:|
| All compared stations | 0.373 | 1.448 |
| 0.05 ≤ x/c ≤ 0.90 | 0.177 | 0.390 |

| x/c | Cp reference | Cp FlightTreat | Absolute error | Relative error |
|---:|---:|---:|---:|---:|
| 0.0024 | -10.179 | -11.627 | -1.448 | -14.2% |
| 0.0045 | -9.720 | -10.842 | -1.122 | -11.5% |
| 0.0087 | -9.043 | -9.496 | -0.453 | -5.0% |
| 0.0130 | -8.672 | -8.393 | 0.279 | 3.2% |
| 0.0168 | -6.161 | -7.582 | -1.421 | -23.1% |
| 0.0467 | -3.998 | -4.666 | -0.668 | -16.7% |
| 0.0770 | -3.167 | -3.518 | -0.351 | -11.1% |
| 0.0965 | -2.686 | -3.075 | -0.390 | -14.5% |
| 0.1463 | -2.050 | -2.351 | -0.301 | -14.7% |
| 0.1745 | -1.831 | -2.070 | -0.239 | -13.1% |
| 0.2874 | -1.236 | -1.418 | -0.182 | -14.7% |
| 0.3179 | -1.126 | -1.293 | -0.167 | -14.9% |
| 0.3809 | -0.927 | -1.075 | -0.148 | -16.0% |
| 0.4439 | -0.727 | -0.902 | -0.175 | -24.0% |
| 0.5090 | -0.593 | -0.730 | -0.137 | -23.1% |
| 0.5764 | -0.460 | -0.593 | -0.133 | -28.9% |
| 0.6351 | -0.348 | -0.481 | -0.133 | -38.2% |
| 0.6981 | -0.236 | -0.368 | -0.132 | -56.1% |
| 0.7611 | -0.168 | -0.259 | -0.091 | — |
| 0.8285 | -0.099 | -0.139 | -0.039 | — |
| 0.8937 | -0.053 | -0.015 | 0.038 | — |
| 0.9546 | -0.050 | 0.098 | 0.148 | — |

At 0° the mid-chord mean absolute Cp error is 0.011 and the largest mid-chord absolute error is 0.030. The mid-chord band is the size of a rough photocopy digitising, so it does not support a tighter claim. The largest error on the full set is 0.207 at x/c = 0.0053. At 10° the coupling converged flag is yes and separated is no. The mid-chord mean absolute error is 0.045 (largest 0.095). The mean signed error on the compared stations is -0.053. A run with an unrecovered separation is not an attached-flow agreement. At 15° the solver separated flag is yes, the coupling converged flag is no, and the largest absolute Cp error on the compared stations is 1.448. That 15° distribution is recorded so the failure is visible. It is not an accuracy claim.

## Drag

Drag is compared only where two things are both true: the reference is the untripped Abbott polar at Re = 6×10⁶, and this solver did not leave an unrecovered laminar separation. A reattached bubble is included. Abbott CD is read at the CL FlightTreat produced, because the file is a drag polar against lift rather than against angle. The NASA file says the digitising is only approximate because the book plot is poor. A difference of a few ten-thousandths can be the digitising.

| α (deg) | CL FlightTreat | CD FlightTreat | CD pressure | CD friction | CD Abbott at that CL | Absolute error | Relative error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | -0.0009 | 0.00596 | 0.00070 | 0.00526 | 0.00591 | 0.00006 | 1.0% |
| 0.01 | 0.0003 | 0.00596 | 0.00070 | 0.00526 | 0.00591 | 0.00006 | 0.9% |
| 2.15 | 0.2373 | 0.00633 | 0.00104 | 0.00528 | 0.00599 | 0.00033 | 5.6% |
| 4.11 | 0.4527 | 0.00701 | 0.00194 | 0.00507 | 0.00657 | 0.00043 | 6.6% |
| 6.01 | 0.6674 | 0.00827 | 0.00351 | 0.00476 | 0.00783 | 0.00044 | 5.7% |
| 8.08 | 0.9212 | 0.00950 | 0.00534 | 0.00416 | 0.00961 | -0.00011 | -1.2% |
| 10.10 | 1.1512 | 0.01187 | 0.00768 | 0.00419 | 0.01211 | -0.00024 | -2.0% |

At 0° the absolute CD error against the digitised Abbott value is 0.00006 (1.0%). At 6.01° the absolute CD error is 0.00044 (5.7%). Pressure drag at that station is 0.00351 and friction drag is 0.00476. An unrecovered laminar separation, one that never reaches free-shear transition, is omitted. A bubble that reattaches stays in the table: its drag is the surface pressure integral plus skin friction, with zero wall shear only inside the bubble. The wake momentum defect is a separate number and is not substituted for it.

## Wake momentum defect

The published CD above is the surface pressure integral plus skin friction. After that integral, the two wall layers are joined and marched one chord downstream as a single wake with no wall shear. The march holds the unresolved trailing-edge speed at the last resolved station, and streamwise derivatives are formed only on the resolved stations. At 0° those two upper-surface speeds are both 0.875. `cd_momentum` is `2 θ (Ue)^((H+5)/2)` at the last wake station. It is recorded here and is not the CD in the table above.

| α (deg) | CD surface | CD wake momentum | CD Abbott at the solved CL |
|---:|---:|---:|---:|
| 0.00 | 0.00596 | 0.00559 | 0.00591 |
| 0.01 | 0.00596 | 0.00559 | 0.00591 |
| 2.15 | 0.00633 | 0.00586 | 0.00599 |
| 4.11 | 0.00701 | 0.00617 | 0.00657 |
| 6.01 | 0.00827 | 0.00664 | 0.00783 |
| 8.08 | 0.00950 | 0.00568 | 0.00961 |
| 10.10 | 0.01187 | 0.00607 | 0.01211 |
| 12.13 | 0.01476 | 0.00648 | — |

On these stations the wake defect is not substituted for the published drag. A station with an unrecovered separation is not in this table. The direct wake is not a separated-flow drag model.

## Separation and boundary layer

Arc length is measured from the geometric leading edge along the surface. `bubble` is a laminar-separation onset. `reattach` is free-shear transition followed by an attached turbulent restart that stayed attached on its first resolved step. `separation` is an unrecovered separation. A missing entry was not predicted.

| α (deg) | Upper bubble s | Upper reattach s | Upper separation s | Lower bubble s | Lower reattach s | Lower separation s | Iterations | Residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -4.01 | — | — | — | — | — | — | 15 | 2.30e-06 |
| -2.12 | — | — | — | — | — | — | 15 | 1.46e-06 |
| 0.00 | — | — | — | — | — | — | 14 | 1.13e-07 |
| 0.01 | — | — | — | — | — | — | 14 | 1.13e-07 |
| 2.15 | — | — | — | — | — | — | 15 | 5.78e-07 |
| 4.11 | — | — | — | — | — | — | 15 | 2.33e-06 |
| 6.01 | — | — | — | — | — | — | 16 | 6.07e-07 |
| 8.08 | — | — | — | 0.933 | 0.959 | — | 6 | 3.33e-05 |
| 10.10 | — | — | — | 0.959 | 0.980 | — | 8 | 1.96e-05 |
| 12.13 | — | — | — | 0.970 | 0.995 | — | 16 | 6.16e-07 |
| 15.27 | — | — | — | 0.980 | 1.001 | — | 20 | 2.82e-04 |
| 18.18 | — | — | 1.007 | 0.995 | — | 0.995 | 20 | 2.36e-03 |

Skin friction is zero between a laminar-separation onset and reattachment, and downstream of an unrecovered separation. Momentum thickness is not held constant there: the laminar part follows the momentum integral with Cf = 0, and a turbulent separated part uses Head's entrainment evaluated at H = 2.8. θ and δ* at the trailing edge are the values the wake is started from. They are not a second drag.

## What was validated, and what was not

- **CL** was compared with Ladson at matched Reynolds number and Mach number on the 120-grit table. The section is symmetric at 0°. Through 6° the relative lift error runs from 2.9% to 6.1%. It is a real disagreement. The inviscid thick-section circulation is still above the measured slope. The wake source sheet carries the net displacement flux the vortex boundary condition cannot shed. That mass changes the circulation only by the sheet's induced velocity, which is a small fraction of the gap that remains.
- **Cp** was compared with the digitised Gregory upper-surface distributions at Re = 2.88×10⁶. At 0° the mid-chord mean absolute error is 0.011. At 10° and 15° the tables record whatever the solver produced. A distribution from an unrecovered separation, or from a coupling that did not converge, is not an attached-flow agreement.
- **CD** was compared with the digitised untripped Abbott polar where the march did not leave an unrecovered laminar separation. At zero lift and at 6.01° the absolute CD errors are both reported in the table. They are outside a few ten-thousandths of digitising. Tripped Ladson drag was not used, because the trip condition is not what this solver computes.

## Remaining limitations

- The inviscid vortex-panel circulation of this thick section is still steeper than the Ladson and McCroskey slopes. The vortex sheet is given the zero-mean transpiration. The removed net flux is emitted by a source sheet on the one-chord wake, together with that wake's change in displacement flux. The sheet starts 0.02 chord downstream of the trailing edge, the same offset the wake edge-speed sample uses, so the first source panel is not on the trailing-edge collocation. The complex source potential is not a boundary value: its branch cut runs back through the airfoil. The sheet's velocity is what the panel system sees. Its strength is the mass balance, not a factor fitted to Ladson. The induced velocity is too small to remove the remaining lift bias. A later pass that leaves an already settled boundary layer is rejected and the settled pass is kept.
- There is no stall model. The upper-surface turbulent march on this mesh stays attached through the angles where the Ladson lift is still rising, and at 18° the calculated CL is still far above the stalled measurement. A separated shear layer is marched only after a resolved station reaches H = 2.8 or the skin friction collapses. On this 120-panel mesh that happens at the trailing edge, too late to unload the suction peak.
- A lower-surface laminar separation that reattaches (onset s=0.933, reattachment s=0.959) is what this 120-panel mesh produces at 8.08°. Wall shear is zero only inside that bubble. An unrecovered laminar separation still withholds L/D. The direct wake is not a separated-flow drag model, and its momentum defect is not the published drag.
- Michel transition is not a grit trip at 5% chord. A tripped-drag comparison would mix two boundary layers.
- Gregory Cp and Abbott CD were digitised from plots. NASA marks both files as only approximate. Differences smaller than a few hundredths in Cp, or a few ten-thousandths in CD, should not be read as a measured improvement.
- One mesh is reported in the tables above: 120 cosine panels. Pressure drag on this contour still follows the inviscid quadrature residue, which falls off slowly as the panel count rises and is not a converged form drag. Skin friction and the Squire–Young defect move much less. The defect is not the published CD. A finer or coarser mesh will also move Cp at the leading edge and can move the separation flag.
- The 85–95% accuracy target in the root README is not what this comparison measured.

## Reproduce

```bash
python tests/test_naca0012_accuracy.py
python tests/naca0012_accuracy.py --write
```

The test solves the cases above and checks that this file still matches that run. `--write` regenerates the file after a solver change. Regenerating the file does not make a larger error into an agreement; the tables are the record.
