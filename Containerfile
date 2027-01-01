FROM docker.io/library/python:3.13-slim-trixie@sha256:493c6c74ffc9a9c235ac232846b1fef2820e08dcdf3ac3218b31a9ca074ff66d
WORKDIR /opt/prod/ai
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.txt
COPY ai/__init__.py ai/
COPY ai/constants/DAI.py ai/constants/DInference.py ai/constants/
COPY ai/activity/ ai/activity/
COPY ai/entity/ ai/entity/
COPY ai/interface/__init__.py ai/interface/DbMgr.py ai/interface/Astra.py ai/interface/UsageDb.py ai/interface/Pilot.py ai/interface/
COPY ai/server/ ai/server/
USER 65532:65532
RUN python -m ai.server.InferenceServer --help
EXPOSE 8080
ENTRYPOINT ["python", "-m", "ai.server.InferenceServer"]
CMD ["--host", "0.0.0.0", "--config", "/run/ai/config.json"]
