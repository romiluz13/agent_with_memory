# support-assistant

The assistant behind the chat widget of our shop. `support.api.handle` is what the web server calls.

```bash
docker run -d -p 127.0.0.1:27017:27017 mongodb/mongodb-atlas-local:8.0
pip install -e ".[dev]"
pytest
```

- `support/api.py`: the requests, one `action` each.
- `support/agent.py`: how our agents are built.
- `support/tools.py`: what the assistant can do, such as asking the returns expert.
- `support/settings.py`: all settings, read from the environment. `CHAT_MODEL=stub` and
  `SMALL_MODEL=stub` answer without a provider, which is what the tests use.

Keep changes small, and keep the tests passing.
