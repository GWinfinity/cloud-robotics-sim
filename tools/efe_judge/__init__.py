"""EFE Phase 2 judge servers (run under the suite-pinned venvs, not the project venv).

Each server is a stdio JSON-lines process: one init command, then batched
step/verdict commands, transport base64-encoded float64 buffers. The project
runtime spawns them via :mod:`cloud_robotics_sim.runtime.efe_judge` and never
imports them in-process (the suite venvs pin their own MuJoCo, which cannot
coexist with the project venv's).
"""
