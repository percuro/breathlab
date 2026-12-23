"""Exit codes and timings shared by the worker and the job process (kept apart from
``execute`` so that importing the package does not import the ``-m`` entry point)."""

EXIT_DONE, EXIT_FAILED, EXIT_CANCELLED, EXIT_INVALID = 0, 1, 3, 2

# Technical values, not analysis parameters (dev log M12).
OWNER_TIMEOUT = 15.0  # an attached job stops when its worker's beat stands still this long
GRACE = 10.0  # asked to stop and not returned after this long: end the own process tree
