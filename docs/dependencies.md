# Dependencies and verified environment

Use **Python 3.11 or newer** for this release. Install `requirements.txt` for
the CPU replay: NumPy, SciPy, pandas, Matplotlib, and pytest (the last is for
the tests). After the dependencies are installed, the documented replay
requires no credentials, network, GPUs, model weights, or model server.
Installing the Python packages for the first time may require access to a
package index or predownloaded wheels.

- The headline **paired-interval** command also needs a C++17 compiler and a
  POSIX-style shared-library toolchain (`c++` by default, or set `CXX`).
  The point-estimate command does not compile anything. Replaying Figures 2
  and 5 requires the band CSV produced by the interval command. A native
  Windows/MSVC build is not covered by this release check.
- The optional WebShop pool validator and the file-manifest checker use the
  Python standard library. Neither acquires model outputs.

The clean-extraction check used **Linux x86-64**, CPython **3.13.13**,
NumPy **2.4.4**, SciPy **1.17.1**, pandas **3.0.2**, Matplotlib **3.11.2**,
pytest **9.0.3**, and GCC/G++ **11.5.0**. These are the observed versions
for the verified environment, not a guarantee for every combination allowed
by `requirements.txt`. Use these versions to narrow down a replay discrepancy.

## Optional dependencies for the baseline helpers

These are **not** used when replaying Table 2 from archived scores. They are
needed only if you call the corresponding numerical helper on new inputs
and use its default backend:

| Package | Use |
|---|---|
| `thefuzz` | Default fuzzy string distance used by the candidate/decision helpers in `turf.baselines.multistep` and `turf.baselines.uprop`. A compatible supplied distance function can avoid this dependency where the API supports it. |
| `rouge-score` | ROUGE-L for the default SNNE similarity callable. |
| `torch`, `transformers` | Optional SAUP encoder backend. Instantiate it only if you have the configured model files or access to fetch them. A caller with precomputed distances can instead supply the distance function. |

The optional backends do not turn the ZIP into a raw baseline-inference
pipeline: callers must separately provide the required trajectories,
likelihoods, and NLI or other similarity inputs. See the [baseline mapping](baselines.md).
