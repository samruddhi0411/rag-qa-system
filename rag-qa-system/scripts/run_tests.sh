#!/usr/bin/env bash
# scripts/run_tests.sh — run the full integration test suite

set -euo pipefail

echo "======================================="
echo " RAG Q&A System — Integration Tests"
echo "======================================="

cd "$(dirname "$0")/.."

# Wipe any leftover test ChromaDB data
rm -rf chroma_data/test_*

pytest tests/ \
  -v \
  --tb=short \
  --color=yes \
  -q \
  2>&1

echo ""
echo "✅  All tests passed"
