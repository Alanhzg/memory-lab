from memory_lab.telemetry.events import emit, protected
from typing import Protocol


class Tokenizer(Protocol):
    name: str
    unit: str

    def count(self, text: str) -> int: ...


class Characters:
    name = "unicode"
    unit = "characters"

    def count(self, text):
        return len(text)


class AnswerModel(Protocol):
    name: str

    def answer(self, prompt: str, query: str, context: str, seed: int) -> dict:
        """Return used_ids, cited_ids and the actual number of calls including retries."""
        ...


def assemble(trace, snippets, task, config, tokenizer, model=None):
    if (tokenizer.name, tokenizer.unit, getattr(model, "name", None)) != (
            config["tokenizer"], config["unit"], config["model"]):
        raise ValueError("Adapter mismatch")
    lines, ids = [], []
    for rid, version, text in snippets:
        line = f"[{rid}@v{version}] {text}"
        if tokenizer.count("\n".join(lines + [line])) > config["budget"]:
            break
        lines.append(line)
        ids.append(rid)
    context = "\n".join(lines)
    trace.update(context_ids=ids, context_size=tokenizer.count(context),
                 sent_ids=[], used_ids=None, cited_ids=None, calls=0, model_latency_ms=None)
    emit("context.assembled", body=protected(context), ids=ids, size=trace["context_size"],
         budget=config["budget"], unit=tokenizer.unit, excluded=[r for r,_,_ in snippets[len(ids):]])
    if model is not None:
        from time import perf_counter
        start = perf_counter()
        emit("answer.request", model=model.name, prompt=protected(config["prompt"]), ids=ids)
        result = model.answer(config["prompt"], task["query"], context, config["seed"])
        trace.update(sent_ids=ids, used_ids=result["used_ids"], cited_ids=result["cited_ids"],
                     calls=result["calls"], usage="reported",
                     model_latency_ms=(perf_counter() - start) * 1000)
    return context
