# Specs

Non-trivial changes start here. One file per change: `specs/NNN-<slug>.md`, copied from
[`_template.md`](_template.md).

1. **Spec** — goal, expected behaviour, acceptance criteria as commands, out of scope.
   Agreed before any code is written.
2. **Plan** — the files to touch and the order, added to the spec under *Expected behaviour*
   when it is not obvious. Open questions go to the owner, not into a guess.
3. **Implement** — on a branch, in small Conventional Commits. The test that would have caught
   the change lands with it.
4. **Verify** — run every acceptance command and paste the relevant output into
   *Verification log*. Touching preprocessing or prediction also means checking against the real
   artifacts (`uv run pytest -m real_artifacts`); touching the API or the Dockerfile means building
   the image and hitting `/health` and `/predict`.

Trivial changes (typos, a dependency bump with green CI) skip the spec.
