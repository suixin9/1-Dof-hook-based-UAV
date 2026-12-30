"""Reproduce the scoped 78 checks; preserves the original preflight test log."""
import importlib
import json
import argparse
from pathlib import Path
import unittest


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=root)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / 'final_test_results.json'
    if target.exists():
        raise RuntimeError('Use a copied output directory to preserve prior results')
    protocol = json.loads((root / 'test_results.json').read_text())
    prefix = 'quadcopter_hook_onedof.tests.'
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(prefix + x)
                               for x in protocol['modules'])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed_functions = []
    for name in protocol['function_tests']:
        module, function = name.split('.')
        getattr(importlib.import_module(prefix + module), function)()
        passed_functions.append(name)
    summary = dict(unittest_count=result.testsRun,
                   function_tests=passed_functions,
                   total=result.testsRun + len(passed_functions),
                   failures=len(result.failures), errors=len(result.errors),
                   passed=result.wasSuccessful())
    target.write_text(json.dumps(summary, indent=2) + '\n')
    if not summary['passed']:
        raise SystemExit(1)
