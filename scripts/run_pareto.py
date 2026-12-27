"""Standalone entry point for the v2 time versus energy sweep."""
import sys

if __package__:
    from .run_v2_suite import main
else:
    from run_v2_suite import main

if __name__ == '__main__':
    main(['--pareto', *sys.argv[1:]])
