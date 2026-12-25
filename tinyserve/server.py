"""HTTP API. One background thread owns the engines; handlers only exchange messages."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .engine import Request
from .router import Route, Router
from .sampling import SamplingParams
from .tokenizer import BPETokenizer


class CompletionBody(BaseModel):
    prompt: str = Field(min_length=1)
    model: str = "auto"
    max_tokens: int = Field(64, ge=1)
    temperature: float = Field(0.8, ge=0)
    top_k: int = Field(0, ge=0)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int | None = None
    stream: bool = False


@dataclass(eq=False)
class Job:
    ids: list[int]
    params: SamplingParams
    model: str
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    route: Route | None = None
    request: Request | None = None
    sent: int = 0
    cancelled: bool = False

    def emit(self, kind: str, value) -> None:
        try:
            self.loop.call_soon_threadsafe(self.events.put_nowait, (kind, value))
        except RuntimeError:
            self.cancelled = True  # the event loop has closed


class Worker(threading.Thread):
    def __init__(self, router: Router):
        super().__init__(daemon=True)
        self.router, self.inbox, self.stopping = router, queue.Queue(), False
        self.jobs: list[Job] = []

    def run(self) -> None:
        while not self.stopping:
            self._accept(block=not self.router.busy)
            try:
                self.router.step()
            except Exception as error:  # report it to callers instead of hanging them
                for job in self.jobs:
                    job.emit("failed", f"{type(error).__name__}: {error}")
                    job.cancelled = True
            for job in list(self.jobs):
                self._update(job)

    def _accept(self, block: bool) -> None:
        while True:
            try:
                job = self.inbox.get(block=block, timeout=0.1 if block else None)
            except queue.Empty:
                return
            block = False
            try:
                job.route, job.request = self.router.submit(job.ids, job.params, job.model)
                self.jobs.append(job)
            except ValueError as error:
                job.emit("rejected", str(error))

    def _update(self, job: Job) -> None:
        r = job.request
        if job.cancelled:
            self.router.engines[job.route.model].cancel(r)
            self.jobs.remove(job)
            return
        if len(r.output) > job.sent:
            job.emit("tokens", r.output[job.sent :])
            job.sent = len(r.output)
        if r.done:
            job.emit("done", None)
            self.jobs.remove(job)


def create_app(router: Router, tokenizer: BPETokenizer) -> FastAPI:
    worker = Worker(router)

    @asynccontextmanager
    async def lifespan(_):
        worker.start()
        yield
        worker.stopping = True
        worker.join(timeout=5)

    app = FastAPI(title="TinyServe", lifespan=lifespan)

    def summary(job: Job) -> dict:
        return {
            "model": job.route.model,
            "routing": job.route.reason,
            "usage": {
                "prompt_tokens": len(job.ids),
                "completion_tokens": len(job.request.output),
                "cached_tokens": job.request.cached_tokens,
            },
        }

    @app.get("/health")
    def health():
        return {"ok": worker.is_alive()}

    @app.get("/stats")
    def stats():
        return {
            name: {
                "running": len(e.running),
                "waiting": len(e.waiting),
                "steps": e.steps,
                "preemptions": e.preemptions,
                "kv": e.cache.stats(),
            }
            for name, e in router.engines.items()
        }

    @app.post("/v1/completions")
    async def completions(body: CompletionBody):
        params = SamplingParams(body.max_tokens, body.temperature, body.top_k, body.top_p, body.seed)
        ids = tokenizer.encode(body.prompt)
        job = Job(ids, params, body.model, asyncio.get_running_loop())
        worker.inbox.put(job)
        kind, value = await job.events.get()
        if kind == "rejected":
            raise HTTPException(400, value)
        if kind == "failed":
            raise HTTPException(500, value)

        async def events():
            nonlocal kind, value
            try:
                while kind == "tokens":
                    yield value
                    kind, value = await job.events.get()
                if kind == "failed":
                    raise RuntimeError(value)
            finally:
                job.cancelled = True  # frees the blocks if the client went away

        if not body.stream:
            output = [t for chunk in [c async for c in events()] for t in chunk]
            return {"text": tokenizer.decode(output), **summary(job)}

        async def sse():
            output, text = [], ""
            async for chunk in events():
                output += chunk
                # A character can span tokens, so hold back an incomplete one.
                full = tokenizer.decode(output)
                stable = full.rstrip("\ufffd")
                if len(stable) > len(text):
                    yield f"data: {json.dumps({'text': stable[len(text) :]})}\n\n"
                    text = stable
            full = tokenizer.decode(output)
            if len(full) > len(text):
                yield f"data: {json.dumps({'text': full[len(text) :]})}\n\n"
            yield f"data: {json.dumps({'text': '', **summary(job)})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app
