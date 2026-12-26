# Independent strong-coupling check for the translating cylinder

This test solves the streamwise structural equation by a bracketed
velocity search. It uses the same AMReX flow operator as the production
driver. The structural residual, stopping test and time histories are
independent. The experiment tests coupling convergence for four physical
steps on one grid. Spatial resolution and physical accuracy require
separate evidence.

## Run

Build the test target with IBM and testing enabled. The target also
builds the flow application. CTest uses temporary storage.

```sh
cmake --build "$build" --target avwis_ibm_regular_root
ctest --test-dir "$build" -R '^avwis_ibm_regular_root$' --output-on-failure
```

Use a new output directory to retain the individual trial evaluations,
the production trajectories and the comparison. An MPI build accepts
the additional option `--ranks 4`.

```sh
python3 -B "$port/tests/ibm/regular_root_audit.py" \
  --probe "$build/avwis_ibm_regular_root" --exe "$build/avwis_ibm_flow" \
  --work "$job/root"
```

## Scalar equation

For an accepted history \((x_n,v_n),(x_{n-1},v_{n-1})\), define

\[
 a = \frac{3}{2\Delta t}, \qquad
 b = \frac{4x_n-x_{n-1}}{2\Delta t}, \qquad
 c = \frac{4v_n-v_{n-1}}{2\Delta t}.
\]

The candidate displacement is \(x=(b+v)/a\). Each evaluation calls
`Advance::trial` with this pair and integrates the new pressure and viscous
force on the grid faces. The projected area is independently known from
ten occupied rows and four spanwise layers of square faces with side 1/8,
giving \(A=0.625\). The C++ probe checks the measured area. With
\(F(v)=2(F_p+F_\nu)/A\), the scalar equation is

\[
 g(v)=v-\frac{a(c+\mu_s F(v))-r^2b}{a(a+2\zeta r)+r^2}=0.
\]

The parameters are \(\Delta t=0.005\), \(r=2\), \(\zeta=0.1\), and
\(\mu_s=0.01\). The initial and preceding structural states are at
rest. The flow starts with uniform `legacy_regular` initialization and uses
`legacy_cn` momentum with `moving_wall` interpolation. Every evaluation
starts from the same last accepted physical state.

The endpoint speeds \(-0.04,0.04\) must give opposite signs. The C++
reference uses a bracketed secant with a midpoint safeguard and rejects
each candidate. Once \(|g|\le5\times10^{-13}\), it verifies opposite
signs at offsets of \(\pm5\times10^{-12}\), repeats the evaluation,
accepts it once and shifts its own physical history. The sign tests check
a local crossing. They provide no global uniqueness guarantee.

## Evidence

* `bracket.csv` records both endpoints, every interior trial, both local
  probes and the reevaluated accepted state. The Python audit reconstructs
  the sign bracket and checks each proposed velocity against its secant
  or midpoint formula.
* The production application uses Aitken relaxation with a maximum of
  24 iterations. The two runs use coupling tolerances of \(10^{-9}\)
  and \(10^{-11}\). For each independent trajectory, Python substitutes
  the measured force and its accepted states into both BDF2 equations
  and solves the linear correction system at that fixed force. This
  checks the production defect before relaxation.
* `roots.json` records signed production minus reference differences in
  position, speed, pressure force, viscous force and structural input
  force. Tighter stopping must decrease each maximum absolute difference
  or reach the corresponding absolute comparison floor. The bounds and
  floors are specific to the four-step fixture. They are stored with
  the measurements. Both algorithms must separately meet the momentum
  limit \(10^{-12}\) and divergence limit \(10^{-10}\).
* Limiting the production iteration to two attempts at \(10^{-11}\) must
  leave the seed as the only output row and publish no checkpoint.

## Scale of the comparison bounds

The convergence test accepts a smaller maximum error or an error below
the comparison floor. If the looser run already lies below that floor,
the tighter run must stay below it. No convergence ratio is required
within this range. A separate absolute limit applies to each run.

For the two local probes, the full bracket width is \(10^{-11}\) in
speed. The displacement increments satisfy
\[
 x_j-x_{j-1} = (x_{j-1}-x_{j-2})/3 + 2\Delta t\,v_j/3.
\]
With equal starting states a uniform speed perturbation \(e_v\) produces
at most \(4\Delta t\,e_v\) in displacement after four steps. Thus one
bracket width gives \(2\times10^{-13}\), inside the displacement floor
of \(3\times10^{-13}\).

Writing \(K=a+2\zeta r+r^2/a\), a change in the scalar residual at fixed
history and speed is equivalent to an input-force change of
\(K\,|\delta g|/\mu_s\). Here \(K=300.41333\ldots\). Two root evaluations
at the residual limit span about \(3.00\times10^{-8}\) in structural
force, or \(9.39\times10^{-9}\) in summed integrated force. This
conversion concerns the force in the structural equation. It cannot
separate pressure and shear, or bound the error of a new flow solution.

The table gives the absolute regression limits for each trajectory at
coupling tolerance \(\tau\). The constant term is the comparison floor.

| Quantity | Limit |
| --- | ---: |
| Speed | \(8\tau+10^{-11}\) |
| Displacement | \(8(4\Delta t)\tau+3\times10^{-13}\) |
| Pressure force | \(800\tau+10^{-8}\) |
| Viscous force | \(4\tau+10^{-10}\) |
| Structural input force | \(3000\tau+5\times10^{-8}\) |

These are fixture-specific engineering checks. The speed multiplier
allows for repeated local errors. For orientation, applying the absolute
BDF2 history weights \(4/3,1/3\) to a unit local error at every step
without force feedback gives a fourth-step bound of \(208/27\), below
eight. The pressure scale for unit density, diameter one and reference
area 0.5 is \(0.5(8\tau)/\Delta t\). The viscous scale for interface
area \(2A\), viscosity 0.01 and spacing \(h=0.125\) is
\(2A(0.01/h)(8\tau)\), with margin for the gradient stencil. The
integrated force limits combine by the triangle inequality and the
factor \(2/A\). These estimates do not establish a general bound on
the sensitivity of the pressure solve or the moving geometry.

## Four-step observations

In Slurm job 1954867 the CPU, four-rank MPI and A100 CUDA runs each
reported `BRACKETED_MOVING_WALL_ROOTS`. All three used four bracketed solves. Each took seven fluid
evaluations including two endpoint checks, two interior trials, the
two local sign probes and the final accepted evaluation. Across the
accepted roots, the largest absolute scalar defect was
\(4.25\times10^{-14}\). The maximum momentum residual was
\(9.13\times10^{-13}\) or less and the largest divergence was
\(9.53\times10^{-11}\) or less.

| Production tolerance | Iterations per step | Max speed difference | Max position difference | Max structural force difference |
| --- | --- | ---: | ---: | ---: |
| \(10^{-9}\) | 3, 3, 3, 3 | \(2.81\times10^{-10}\) | \(3.93\times10^{-12}\) | \(2.94\times10^{-8}\) |
| \(10^{-11}\) | 4, 4, 3, 3 | \(4.67\times10^{-12}\) | \(2.88\times10^{-14}\) | \(5.70\times10^{-10}\) |

### Why the native trajectory differs

The following comparison uses the verified native strong-coupling
cylinder run from job 1954394 (`fsi-4_1e-11`) and its final recorded
iterate at each step. The reference column uses the CPU roots above. Native z is
the streamwise x component here. The two force columns are already
normalized inputs to the structure equation.

| Step | Native speed | Independent speed | Native force | Independent force |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.005448768 | 0.007055802 | 163.6883 | 211.9656865 |
| 2 | 0.0000190852 | 0.011881770 | 0.5733450 | 74.7246987 |
| 3 | 0.00001953742 | 0.014932769 | 0.5869302 | 43.9222213 |
| 4 | 0.00001972490 | 0.016791807 | 0.5925623 | 26.0185668 |

The original driver leaves the two physical structure histories stale,
stops on an above-tolerance change and repeats its search without updating
the forced velocities after startup. The moving-wall calculation updates
all three. The independent root supports its stopping decision for this
coupled operator. A converged root alone cannot validate the physical
load trajectory against the native run.

The fixed-load history replay from job 1954686 (`history-cpu`) helps
interpret the fourth-step difference.
Shifting the history with the original loads changes speed by about
\(0.00808303\). Replacing those recorded loads with the production
sequence at \(10^{-9}\) changes it by another \(0.00868905\). The
remaining speed difference is about \(-2.85\times10^{-10}\). The
load-replacement term includes all differences in the flow and coupling
sequence. It cannot be assigned entirely to a single boundary treatment.
See `history_replay.py` and the paired run in `REGULAR_PROJECTION.md`.
