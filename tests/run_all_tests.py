#!/usr/bin/env python3
"""
Run All Simple Agent Tests

Simple test runner that executes both test files sequentially.
"""

import os
import sys
import subprocess
from pathlib import Path

def run_test(test_file):
    """Run a single test file."""
    print(f"\n{'='*80}")
    print(f"🧪 RUNNING: {test_file}")
    print(f"{'='*80}")
    
    try:
        result = subprocess.run([sys.executable, test_file], cwd=Path(__file__).parent.parent)
        if result.returncode == 0:
            print(f"✅ {test_file} PASSED")
            return True
        else:
            print(f"❌ {test_file} FAILED (exit code: {result.returncode})")
            return False
    except Exception as e:
        print(f"❌ {test_file} ERROR: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Simple Agent Test Suite")
    print("Using: OpenRouter + Qwen 3 235B A22B")
    
    tests_dir = Path(__file__).parent
    test_files = [
        tests_dir / "test_simple_intent_agent.py",
        tests_dir / "test_simple_infra_action_agent.py"
    ]
    
    results = []
    for test_file in test_files:
        if test_file.exists():
            success = run_test(str(test_file))
            results.append((test_file.name, success))
        else:
            print(f"⚠️ Test file not found: {test_file}")
            results.append((test_file.name, False))
    
    # Summary
    print(f"\n{'='*80}")
    print(f"📊 TEST SUMMARY")
    print(f"{'='*80}")
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"   {test_name}: {status}")
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
        return True
    else:
        print("❌ Some tests failed")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)