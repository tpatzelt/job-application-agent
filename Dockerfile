# Always-on Telegram bot service for the job application agent.
# Chrome is installed for botasaurus's headless-browser fallback
# (JS-rendered ATS pages); amd64 only — on arm64 swap in `chromium`
# or set browser_fallback = false in pyproject.toml.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends wget gnupg ca-certificates \
    && wget -qO- https://dl.google.com/linux/linux_signing_key.pub \
        | gpg --dearmor -o /usr/share/keyrings/google-chrome.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/google-chrome.gpg] http://dl.google.com/linux/chrome/deb/ stable main" \
        > /etc/apt/sources.list.d/google-chrome.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends google-chrome-stable \
    && rm -rf /var/lib/apt/lists/*

# Runs as an unprivileged user (uid/gid 1000, the host user that owns
# /opt/dockerdata/job-agent). The app itself writes only to /app/data, but
# uv wants a cache and botasaurus_requests writes into its own package
# directory at first use, so /app and $HOME belong to that user too.
RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin app

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY src ./src
COPY scripts ./scripts
RUN mkdir -p /app/data && chown -R app:app /app

USER app

VOLUME ["/app/data"]
EXPOSE 8765

CMD ["uv", "run", "--no-sync", "python", "-m", "src.bot_service"]
