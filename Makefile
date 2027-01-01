.PHONY: install test lint inspect train-smoke quant-smoke benchmark

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests scripts

test:
	pytest -v

inspect:
	pocket-pretrain inspect --config configs/qwen4_200m_fsdp.yaml

train-smoke:
	pocket-pretrain train --config configs/tiny_smoke.yaml --steps 30

quant-smoke:
	pocket-pretrain quantize --config configs/tiny_smoke.yaml

benchmark:
	python scripts/run_benchmarks.py
