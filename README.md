# Robustness of Stream-based Runtime Verification under Uncertain Traces

## Setup

```bash
pip install -e tools/timescales   # install the Timescales trace generator (editable)
```

Java and Python 3 are the only other requirements; the TeSSLa engine is vendored at
`tools/TeSSLa/tessla-assembly-2.1.0.jar`.

## Commands

```bash
# Generate and run one trace, with tunable bounds and encoding.
python scripts/run_single.py <spec> [--ubound N] [--lbound N] [--condense N] [--failing-end]

# Validate all ten specs per-trace.
python scripts/run_tests.py

# Robustness sweep: perturb traces under the three uncertainty models
# (missing / corrupted / delay) across an event budget, and measure pass rate and
# verdict disagreement per cell. Saves aggregated results only — the full trace set
# would total ~15 GB, so the traces themselves are not written to disk.
python experiments/perturbation_sweep.py

# Encoding trade-off: the same traces written down at six densities and perturbed
# identically, to separate the robustness of the encoding from that of the spec.
python experiments/encoding_tradeoff.py

# Abstract soundness: punch a gap into one signal and check the abstract monitor
# never commits to a verdict the data does not force (soundness + abstention).
python experiments/abstract_soundness.py

# Perfect abstraction: enumerate every filling of a gap and compare the ideal monitor's
# ignorance i against what the abstract monitor achieves (k == i means perfect).
python experiments/abstract_perfect_abstraction.py
```

`<spec>` is one of:

```
absence_after_q            absence_before_r            absence_between_q_and_r
always_after_q             always_before_r             always_between_q_and_r
recurrence_globally        recurrence_between_q_and_r
response_globally          response_between_q_and_r
```

The spec list, its bounds and signals live in the `SPECS` table at the top of
`scripts/run_tests.py`.

## Third-party components

- `tools/TeSSLa/` — TeSSLa 2.1.0, Apache-2.0, © 2015-2024 The TeSSLa Community. The full
  license and the notices are contained in the jar under `META-INF/`.
- `tools/timescales/` — Timescales, GPL-3.0, © Dogan Ulus. See `tools/timescales/LICENSE`.
  It is invoked as an external command and is not linked into the code here.
- `tools/abstract-tessla/` — the abstract TeSSLa library accompanying Leucker et al.,
  *Runtime verification of partial data* (RV 2019), ported to TeSSLa 2.1.0 syntax.

Everything outside `tools/` was written for this thesis.
