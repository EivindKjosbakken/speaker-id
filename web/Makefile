PORT ?= 8008
HOST ?= 127.0.0.1

.PHONY: run dev sync check clean-data

run: ## start the server on http://127.0.0.1:8008
	uv run uvicorn speakerid_web.app:app --host $(HOST) --port $(PORT)

dev: ## same, with auto-reload
	uv run uvicorn speakerid_web.app:app --host $(HOST) --port $(PORT) --reload

sync: ## install the environment
	uv sync

check: ## import the app and render nothing — catches syntax/template wiring errors
	uv run python -c "from speakerid_web.app import app; print('ok', len(app.routes), 'routes')"

clean-data: ## delete every uploaded recording and the app database (never the people DBs)
	rm -rf data/recordings data/voice-samples data/uploads data/app.sqlite*
