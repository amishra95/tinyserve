"""Command line: python -m tinyserve {generate,serve,bench,train,inspect}"""

from __future__ import annotations

import argparse
import sys

import torch

from .embeddings import embed_text
from .engine import Engine
from .memory import plan_blocks
from .quantization import quantize_model
from .router import Router, calibrate, difficulty
from .sampling import SamplingParams
from .speculative import SpeculativeDecoder
from .train import load, load_tokenizer, split_text


def build_router(args, tok) -> Router:
    engines = []
    for name in ("small", "large"):
        model = load(name, args.device)
        if args.quantize:
            model = quantize_model(model, args.quantize)
        budget = None if args.device == "cuda" and not args.kv_mb else int((args.kv_mb or 32) * 1e6)
        # Leave half of the free GPU memory for the second model's pool.
        blocks = plan_blocks(
            model.cfg, 16, model.dtype, model.device, budget, 0.4 if name == "small" else 0.8
        )
        engines.append(Engine(model, blocks))
    ids = tok.encode(split_text()[1])
    samples = [ids[i : i + 64] for i in range(0, len(ids) - 64, len(ids) // 64)]
    threshold = calibrate([difficulty(engines[0].model, s) for s in samples], args.large_share)
    return Router(*engines, threshold=threshold)


def cmd_generate(args, tok):
    params = SamplingParams(args.max_tokens, args.temperature, args.top_k, args.top_p, args.seed)
    ids = tok.encode(args.prompt)
    if args.speculative:
        draft, target = load("small", args.device), load("large", args.device)
        if args.quantize:
            target = quantize_model(target, args.quantize)
        out, s = SpeculativeDecoder(target, draft, args.speculative).generate(ids, params)
        note = f"{s.accepted}/{s.proposed} guesses accepted, {s.target_calls} large-model calls"
    else:
        router = build_router(args, tok)
        route, request = router.submit(ids, params, args.model)
        while router.busy:
            router.step()
        out, note = request.output, f"{route.model} model: {route.reason}"
    print(args.prompt + tok.decode(out))
    print(f"[{note}]", file=sys.stderr)


def cmd_serve(args, tok):
    try:
        import uvicorn

        from .server import create_app
    except ImportError:
        sys.exit('The server needs extra packages: pip install -e ".[serve]"')
    uvicorn.run(create_app(build_router(args, tok), tok), host=args.host, port=args.port)


def cmd_inspect(args, tok):
    """Show tokenization, embedding similarity and routing scores for some texts."""
    model, vectors = load("small", args.device), []
    for text in args.texts:
        ids = tok.encode(text)
        vectors.append(embed_text(model, ids))
        print(f"{text!r}\n  tokens: {[tok.decode([i]) for i in ids]}")
        print(f"  difficulty: {difficulty(model, ids):.2f}")
    if len(vectors) > 1:
        v = torch.stack(vectors)
        print("cosine similarity:")
        for row in (v @ v.T).tolist():
            print("  " + "  ".join(f"{x:.2f}" for x in row))


def main() -> None:
    parser = argparse.ArgumentParser(prog="tinyserve")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help):
        p = sub.add_parser(name, help=help)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        return p

    def serving_options(p):
        p.add_argument("--quantize", type=int, choices=[4, 8], help="weight bits")
        p.add_argument("--kv-mb", type=float, help="KV pool per model (CPU default: 32)")
        p.add_argument("--large-share", type=float, default=0.5, help="traffic for the large model")

    p = command("generate", "complete a prompt")
    p.add_argument("prompt")
    p.add_argument("--model", choices=["auto", "small", "large"], default="auto")
    p.add_argument("--speculative", type=int, metavar="K", help="guess K tokens per step")
    p.add_argument("--max-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int)
    serving_options(p)

    p = command("serve", "start the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    serving_options(p)

    p = command("inspect", "show tokens, similarity and routing scores")
    p.add_argument("texts", nargs="+")

    p = command("bench", "measure every technique")
    p.add_argument("--out", help="folder for RESULTS.md and results.json")

    p = command("train", "train the models again")
    p.add_argument("--steps", type=int, default=1250)
    p.add_argument("--models", nargs="+", choices=["small", "large"], default=["small", "large"])

    args = parser.parse_args()
    if args.command == "train":
        from .train import main as train

        return train(args.steps, args.device, args.models)
    if args.command == "bench":
        from .bench import main as bench

        return bench(args.device, args.out)
    tok = load_tokenizer()
    try:
        {"generate": cmd_generate, "serve": cmd_serve, "inspect": cmd_inspect}[args.command](args, tok)
    except ValueError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
