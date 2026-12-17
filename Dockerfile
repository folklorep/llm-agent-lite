FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
WORKDIR /app
COPY requirements-desk.txt ./
RUN python -m pip install --no-cache-dir -r requirements-desk.txt \
    && mkdir /data && chown 10001:10001 /data
COPY grounded.py action_policy.py desk.py ticket_store.py vector_store.py eval_retrieval.py chunker.py procedures.json desk.html routing_lab.html ./
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=5s --timeout=3s --start-period=15s --retries=5 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=2).read()"]
CMD ["python","desk.py","--host","0.0.0.0","--database","/data/tickets.db"]
