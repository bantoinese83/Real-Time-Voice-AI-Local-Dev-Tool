.PHONY: setup run debug clean test lint

# ── Setup ──────────────────────────────────────────────────────
setup:
	python3.12 -m venv .venv
	.venv/bin/pip install --upgrade pip setuptools wheel
	.venv/bin/pip install -r requirements.txt
	@echo ""
	@echo "✅ Setup complete. Activate with: source .venv/bin/activate"

# ── Run ────────────────────────────────────────────────────────
run:
	.venv/bin/python main.py

debug:
	.venv/bin/python main.py --debug

# ── Test ───────────────────────────────────────────────────────
test:
	.venv/bin/python -m pytest tests/ -v

# ── Lint ───────────────────────────────────────────────────────
lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

# ── Clean ──────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .venv dist build *.egg-info
