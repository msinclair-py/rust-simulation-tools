# AmberTools is the prmtop oracle, for now

What we write to a prmtop is checked by AmberTools, not by our own code. tleap makes a reference prmtop from the same structure, and sander evaluates both at the same coordinates. Every energy term must agree. AmberTools is pinned to one release in CI and used only by tests, never shipped. This exists because round-tripping through our own prmtop reader hid four writer bugs at once (#17): field widths, missing sections, and two 1-4 flag errors. A reader that shares the writer's assumptions cannot catch them.

This is transitional. We are gradually replacing AmberTools, and the goal is for our own implementation to become the oracle. Each tleap reference therefore comes with sander's per-term energies, committed as `reference.energies` next to the prmtop. When our MM energy model reproduces those files on every fixture, a ticket removes the sander CI job and supersedes this ADR.

## Considered Options

- Check readability only (sander and ParmEd load the file): rejected because it misses wrong physics, such as the missing 1-4 pairs.
- Compare against our own reader: rejected because it is exactly what failed.
